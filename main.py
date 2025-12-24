import openai
import torch
import os
import sys
import argparse
import traceback
import multiprocessing
import logging
import functools
import models
import config

from lang_sam import LangSAM
from multiprocessing import Process, Pipe
from io import StringIO
from contextlib import redirect_stdout

from api import API
from env import run_simulation_environment

from prompts.main_prompt import MAIN_PROMPT
from prompts.error_correction_prompt import ERROR_CORRECTION_PROMPT
from prompts.print_output_prompt import PRINT_OUTPUT_PROMPT
from prompts.task_failure_prompt import TASK_FAILURE_PROMPT
from prompts.task_summary_prompt import TASK_SUMMARY_PROMPT

from config import (
    OK, PROGRESS, FAIL, ENDC,
    TASK_COMPLETED, RESET_ENVIRONMENT
)

# Add XMem path
sys.path.append("./XMem/")
print = functools.partial(print, flush=True)

from XMem.model.network import XMem


# ======================================================================
# MAIN PROGRAM
# ======================================================================
if __name__ == "__main__":
    try:
        # -------------------------------
        # SETUP OPENAI CLIENT
        # -------------------------------
        openai.api_key = os.getenv("OPENAI_API_KEY")
        client = openai.OpenAI(api_key=openai.api_key)

        # -------------------------------
        # ARGUMENT PARSER
        # -------------------------------
        parser = argparse.ArgumentParser(description="Main Program.")
        parser.add_argument(
            "-lm", "--language_model",
            choices=["gpt-4o", "gpt-4o-mini", "gpt-4-turbo",
                     "gpt-4", "gpt-3.5-turbo"],
            default="gpt-4o-mini",
            help="select language model"
        )
        parser.add_argument(
            "-r", "--robot",
            choices=["sawyer", "franka"],
            default="sawyer",
            help="select robot"
        )
        parser.add_argument(
            "-m", "--mode",
            choices=["default", "debug"],
            default="default",
            help="select mode"
        )

        args = parser.parse_args()
        print("args:", args)

        # -------------------------------
        # LOGGING
        # -------------------------------
        logger = multiprocessing.log_to_stderr()
        logger.setLevel(logging.INFO)

        # -------------------------------
        # DEVICE SELECTION
        # -------------------------------
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_grad_enabled(False)

        # -------------------------------
        # LOAD MODELS
        # -------------------------------
        logger.info("Loading LangSAM + XMem…")
        langsam_model = LangSAM()
        xmem_model = XMem(
            config.xmem_config,
            "./XMem/saves/XMem.pth",
            device
        ).eval().to(device)
        logger.info("✅ Models loaded.")

        # -------------------------------
        # PIPE + API
        # -------------------------------
        main_connection, env_connection = Pipe()
        api = API(args, main_connection, logger,
                  client, langsam_model, xmem_model, device)

        globals().update({
            # "detect_object": api.detect_object,
            "execute_trajectory": api.execute_trajectory,
            "task_completed": api.task_completed,
            "reset_env": api.reset_env,
            })

        # -------------------------------
        # START ENVIRONMENT
        # -------------------------------
        env_process = Process(
            target=run_simulation_environment,
            name="EnvProcess",
            args=(args, env_connection, logger)
        )
        env_process.start()

        # Wait for environment boot message
        [env_msg] = main_connection.recv()
        logger.info(env_msg)

        # =================================================================
        # MAIN COMMAND LOOP
        # =================================================================
        while True:

            # -------------------------------------------
            # 1. Ask the user for a command ONCE
            # -------------------------------------------
            user_cmd = input("\nEnter a new command: ").strip().lower()
            if not user_cmd:
                continue

            api.command = user_cmd
            main_connection.send(["SET_COMMAND", api.command])

            # -------------------------------------------
            # 2. Build FIRST LLM prompt
            # -------------------------------------------
            messages = []
            error = False

            full_prompt = MAIN_PROMPT \
                .replace("[INSERT EE POSITION]", str(config.ee_start_position)) \
                .replace("[INSERT TASK]", api.command)

            logger.info(PROGRESS + "Generating plan from LLM…" + ENDC)
            messages = models.get_chatgpt_output(
                client, args.language_model,
                full_prompt, messages, "system"
            )
            logger.info(OK + "Plan ready." + ENDC)

            # Reset task flags
            api.completed_task = False
            api.failed_task = False
            api.attempted_task = False

            # =================================================================
            # TASK EXECUTION LOOP
            # =================================================================
            while not api.completed_task:

                new_prompt = ""

                # -----------------------------------------------
                # Execute code blocks from LLM output
                # -----------------------------------------------
                if "```python" in messages[-1]["content"]:
                    blocks = messages[-1]["content"].split("```python")

                    block_num = 0
                    for block in blocks:
                        if "```" not in block:
                            continue

                        code = block.split("```")[0].strip()
                        block_num += 1

                        try:
                            f = StringIO()
                            with redirect_stdout(f):
                                exec(code, globals())
                        except Exception:
                            err = traceback.format_exc()
                            new_prompt += ERROR_CORRECTION_PROMPT \
                                .replace("[INSERT BLOCK NUMBER]", str(block_num)) \
                                .replace("[INSERT ERROR MESSAGE]", err)
                            error = True
                        else:
                            out = f.getvalue()
                            if out.strip() != "" and len(out) < 2000:
                                new_prompt += PRINT_OUTPUT_PROMPT \
                                    .replace("[INSERT PRINT STATEMENT OUTPUT]", out)
                                error = True
                            else:
                                error = False

                # -----------------------------------------------
                # If LLM code had an execution error → retry
                # -----------------------------------------------
                if error:
                    api.completed_task = False
                    api.failed_task = False

                    logger.info(PROGRESS + "Retrying after error…" + ENDC)
                    logger.info(PROGRESS + "Generating new LLM output…" + ENDC)
                    messages = models.get_chatgpt_output(
                        client, args.language_model,
                        new_prompt, messages, "user"
                    )
                    continue

                # -----------------------------------------------
                # If task failed → summarize + retry
                # -----------------------------------------------
                if api.failed_task:
                    logger.info(FAIL + "Task failed, creating summary…" + ENDC)

                    new_prompt += TASK_SUMMARY_PROMPT
                    messages = models.get_chatgpt_output(
                        client, args.language_model,
                        new_prompt, messages, "user"
                    )

                    retry_prompt = MAIN_PROMPT \
                        .replace("[INSERT EE POSITION]", str(config.ee_start_position)) \
                        .replace("[INSERT TASK]", api.command)

                    retry_prompt += TASK_FAILURE_PROMPT.replace(
                        "[INSERT TASK SUMMARY]", messages[-1]["content"]
                    )

                    messages = []
                    api.failed_task = False

                    logger.info(PROGRESS + "Retrying planning…" + ENDC)
                    messages = models.get_chatgpt_output(
                        client, args.language_model,
                        retry_prompt, messages, "system"
                    )
                    continue

                # -----------------------------------------------
                # If no error and no failure → LLM continues
                # -----------------------------------------------
                logger.info(PROGRESS + "Generating next LLM output…" + ENDC)
                messages = models.get_chatgpt_output(
                    client, args.language_model,
                    new_prompt, messages, "user"
                )

            # =================================================================
            # TASK COMPLETE → NOTIFY ENV + RESET ENV
            # =================================================================
            logger.info(OK + "FINISHED TASK!" + ENDC)
            logger.info(PROGRESS + "Notifying env…" + ENDC)

            main_connection.send([TASK_COMPLETED])

            resp = main_connection.recv()
            logger.info(f"[EnvResponse] {resp}")

            if isinstance(resp, list) and resp[0] == TASK_COMPLETED:
                main_connection.send([RESET_ENVIRONMENT])
                reset_resp = main_connection.recv()
                logger.info(f"[EnvReset] {reset_resp}")
                # 🔄 Reset segmentation for next detect_object()
                api.reset_segmentation_state()

            # Prepare for next user command (ensure no stale state)
            messages = []
            error = False
            api.completed_task = False
            api.failed_task = False
            api.attempted_task = False

    except KeyboardInterrupt:
        print("Exiting (KeyboardInterrupt)…")

    except Exception as e:
        print("❌ Fatal exception:", e)
        traceback.print_exc()

    finally:
        if 'main_connection' in locals():
            try:
                main_connection.close()
            except:
                pass

        if 'env_process' in locals() and env_process.is_alive():
            print("Terminating EnvProcess…")
            env_process.terminate()
            env_process.join(timeout=5)

        print("🏁 MAIN EXIT COMPLETE.")
