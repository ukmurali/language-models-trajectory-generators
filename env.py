import pybullet as p
import pybullet_data
import numpy as np
import time
import config
import utils
from robot import Robot
from config import (
    OK, PROGRESS, ENDC,
    EXECUTE_TRAJECTORY,
    RESET_ENVIRONMENT,
    QUERY_OBJECT_POSITIONS,
    TASK_COMPLETED
)

UPRIGHT_ORI = [3.1416, 0.0, 0.0]  # roll 180°, pitch 0, yaw 0


# ============================================================
# ENVIRONMENT
# ============================================================
class Environment:

    def __init__(self, args):
        self.mode = args.mode
        self.can_id = None
        self.can_pos = None
        self.can_ori = None
        self.current_command = None
        self.grasp_constraint = None
        self.has_executed = False
        self.stabilize_object = False

    def load(self):
        p.resetDebugVisualizerCamera(
            config.camera_distance,
            config.camera_yaw,
            config.camera_pitch,
            config.camera_target_position
        )

        self.can_id = p.loadURDF(
            "ycb_assets/002_master_chef_can.urdf",
            config.object_start_position,
            p.getQuaternionFromEuler(config.object_start_orientation_e),
            useFixedBase=False,
            globalScaling=config.global_scaling
        )

        p.changeDynamics(
            self.can_id, -1,
            mass=0.45,

            # Ground interaction
            lateralFriction=3.0,
            rollingFriction=0.02,  # 🔽 lower (prevents tipping impulse)
            spinningFriction=0.02,  # 🔽 lower (prevents spin kick)
            linearDamping=0.04,
            angularDamping=0.04
        )

        self.can_pos, self.can_ori = p.getBasePositionAndOrientation(self.can_id)

        if self.mode == "default":
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)

    def update(self):
        p.stepSimulation()
        time.sleep(config.control_dt)


def keep_can_upright(env):
    if not env.stabilize_object:
        return

    pos, ori = p.getBasePositionAndOrientation(env.can_id)
    target_quat = p.getQuaternionFromEuler([0, 0, 0])

    alpha = 0.25
    new_quat = p.getQuaternionSlerp(ori, target_quat, alpha)

    p.resetBasePositionAndOrientation(env.can_id, pos, new_quat)


# ============================================================
# MAIN LOOP
# ============================================================
def run_simulation_environment(args, env_connection, logger):

    logger.info(PROGRESS + "Setting up environment..." + ENDC)

    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    env = Environment(args)
    env.load()

    robot = Robot(args)
    robot.move(
        env,
        robot.ee_start_position,
        robot.ee_start_orientation_e,
        gripper_open=True,
        is_trajectory=False
    )

    env_connection.send([OK + "Environment ready" + ENDC])

    while True:

        if env_connection.poll():
            msg = env_connection.recv()

            if msg[0] == "SET_COMMAND":
                env.current_command = msg[1]
                logger.info(f"Command updated in environment: {env.current_command}")

                # ----- EXECUTE TRAJECTORY -----

            elif msg[0] == EXECUTE_TRAJECTORY:

                logger.info("ENV: EXECUTE_TRAJECTORY")

                try:

                    # ============================================================

                    # 🔒 SAFETY: Prevent duplicate re-execution of pick/place logic

                    # ============================================================

                    if hasattr(env, "has_executed") and env.has_executed:
                        logger.info("Skipping duplicate EXECUTE_TRAJECTORY request.")

                        continue

                    env.has_executed = True

                    # -------------------------------

                    # DISPATCH BASED ON COMMAND

                    # -------------------------------
                    logger.info("ENV: command:  " + env.current_command)
                    if env.current_command == "pick":

                        logger.info("ENV: PICK_OBJECT")

                        perform_pick(env, robot)

                    elif env.current_command.startswith("pick and place"):

                        logger.info("ENV: PICK_PLACE_OBJECT")

                        perform_pick_place(env, robot)

                    elif env.current_command.startswith("push"):

                        logger.info("ENV: PUSH_OBJECT")

                        perform_push_or_drag(env, env_connection, msg, logger, robot)

                    else:

                        logger.info("ENV: UNKNOWN COMMAND → skipping.")

                        env_connection.send([TASK_COMPLETED])

                        continue

                    env_connection.send([TASK_COMPLETED])

                    continue
                except Exception as e:
                    logger.exception(e)
                    env_connection.send([TASK_COMPLETED, False])

            elif msg[0] == RESET_ENVIRONMENT:
                reset_environment(env, robot)
                env_connection.send([RESET_ENVIRONMENT, True])

            elif msg[0] == QUERY_OBJECT_POSITIONS:
                can_pos, can_ori = p.getBasePositionAndOrientation(env.can_id)
                ee_pos = p.getLinkState(robot.id, config.ee_index_sawyer)[0]
                env_connection.send({
                    "can_position": can_pos,
                    "can_orientation": can_ori,
                    "ee_position": ee_pos
                })

        env.update()


# ============================================================
# PICK
# ============================================================
def perform_pick(env, robot):

    can_pos, _ = p.getBasePositionAndOrientation(env.can_id)
    can_pos = np.array(can_pos)

    # Approach from front
    approach = can_pos + np.array([0.0, -0.15, 0.15])
    robot.move(env, approach, UPRIGHT_ORI, True, True)
    for _ in range(60):
        env.update()

    # Descend vertically
    robot.move(env, can_pos, UPRIGHT_ORI, True, True)
    for _ in range(40):
        env.update()

    # ------------------------------------------------
    # POINT2POINT GRASP (NO ORIENTATION CONSTRAINT)
    # ------------------------------------------------
    env.grasp_constraint = p.createConstraint(
        parentBodyUniqueId=robot.id,
        parentLinkIndex=config.ee_index_sawyer,
        childBodyUniqueId=env.can_id,
        childLinkIndex=-1,
        jointType=p.JOINT_POINT2POINT,
        jointAxis=[0, 0, 0],
        parentFramePosition=[0, 0, 0.08],
        childFramePosition=[0, 0, 0]
    )

    env.stabilize_object = True

    # Visual-only gripper close (NO physics force)
    for j in robot.gripper_joint_indices:
        p.setJointMotorControl2(
            robot.id,
            j,
            p.POSITION_CONTROL,
            targetPosition=robot.gripper_closed_position,
            force=10
        )

    # Lift
    lift_pos = can_pos + np.array([0, 0, 0.25])
    robot.move(env, lift_pos, UPRIGHT_ORI, False, True)

    # 🔥 Stabilize while lifting
    for _ in range(80):
        keep_can_upright(env)
        env.update()


# ============================================================
# PLACE (DETERMINISTIC RELEASE)
# ============================================================
def perform_pick_place(env, robot):

    # -------------------------------
    # PICK
    # -------------------------------
    perform_pick(env, robot)

    # -------------------------------
    # COMPUTE PLACE POSITION
    # -------------------------------
    can_pos, _ = p.getBasePositionAndOrientation(env.can_id)
    can_pos = np.array(can_pos)

    place_pos = utils.get_place_position_from_command(
        env.current_command, can_pos
    )

    CAN_HEIGHT = 0.12
    RELEASE_CLEARANCE = 0.02

    # Lower to correct release height
    place_release = place_pos.copy()
    place_release[2] = CAN_HEIGHT + 0.01

    robot.move(env, place_release, UPRIGHT_ORI,
               gripper_open=False, is_trajectory=False)
    for _ in range(60):
        env.update()

    # Remove constraint
    p.removeConstraint(env.grasp_constraint)
    env.grasp_constraint = None
    for _ in range(30):
        env.update()

    # Open gripper
    robot.move(env, place_release, UPRIGHT_ORI,
               gripper_open=True, is_trajectory=False)
    for _ in range(150):
        env.update()

    # Lift
    lift_after_release = place_release + np.array([0, 0, 0.20])
    robot.move(env, lift_after_release, UPRIGHT_ORI,
               gripper_open=True, is_trajectory=True)
    for _ in range(80):
        env.update()

    # # 🔥 Stabilize during carry (THIS WAS MISSING)
    # for _ in range(80):
    #     keep_can_upright(env)
    #     env.update()
    #
    # # ============================================================
    # # HARD STOP ROBOT (CRITICAL)
    # # ============================================================
    # robot.move(
    #     env,
    #     place_release,  # same pose
    #     UPRIGHT_ORI,
    #     gripper_open=True,
    #     is_trajectory=False  # 🔥 STOP ALL MOTION
    # )
    #
    # for _ in range(20):
    #     env.update()
    #
    # # ============================================================
    # # STOP STABILIZATION (ABSOLUTE)
    # # ============================================================
    # env.stabilize_object = False
    #
    # # DO NOT call keep_can_upright anymore
    # for _ in range(5):
    #     env.update()
    #
    # # ============================================================
    # # DISABLE FINGER COLLISION
    # # ============================================================
    # for f in robot.gripper_finger_links:
    #     p.setCollisionFilterPair(robot.id, env.can_id, f, -1, 0)
    #
    # # ============================================================
    # # ZERO OBJECT VELOCITY
    # # ============================================================
    # p.resetBaseVelocity(env.can_id, [0, 0, 0], [0, 0, 0])
    #
    # # ============================================================
    # # REMOVE CONSTRAINT (REAL RELEASE)
    # # ============================================================
    # if env.grasp_constraint is not None:
    #     p.removeConstraint(env.grasp_constraint)
    #     env.grasp_constraint = None
    #
    # # ============================================================
    # # LET PHYSICS TAKE OVER
    # # ============================================================
    # for _ in range(80):
    #     env.update()


def perform_push_or_drag(env, env_connection, env_connection_received, logger, robot):
    logger.info(PROGRESS + "ENV: HUMAN_LIKE_PUSH" + ENDC)

    try:
        direction = env.current_command.lower()
        distance = float(env_connection_received[2]) if len(env_connection_received) > 2 else 0.12

        # --------------------------------------------------
        # 1. Get can position
        # --------------------------------------------------
        can_pos, _ = p.getBasePositionAndOrientation(env.can_id)
        can_pos = np.array(can_pos)

        grip_z = can_pos[2] + 0.1   # mid-body of can

        # --------------------------------------------------
        # 2. Movement direction
        # --------------------------------------------------
        if "right" in direction:
            move_dir = np.array([1, 0, 0])
        elif "left" in direction:
            move_dir = np.array([-1, 0, 0])
        elif "forward" in direction:
            move_dir = np.array([0, 1, 0])
        elif "back" in direction:
            move_dir = np.array([0, -1, 0])
        else:
            move_dir = np.array([0, 1, 0])

        move_dir = move_dir / np.linalg.norm(move_dir)

        # --------------------------------------------------
        # 3. Gripper encloses the can (SIDE PINCH)
        # --------------------------------------------------
        side_offset = 0.03
        grip_pos = can_pos
        grip_pos[2] = grip_z

        # --------------------------------------------------
        # 4. Approach from above
        # --------------------------------------------------
        approach = grip_pos.copy()
        approach[2] += 0.10

        robot.move(env, approach, UPRIGHT_ORI,
                   gripper_open=True, is_trajectory=True)
        for _ in range(60):
            env.update()

        # --------------------------------------------------
        # 5. Move down with OPEN gripper
        # --------------------------------------------------
        robot.move(env, grip_pos, UPRIGHT_ORI,
                   gripper_open=True, is_trajectory=True)
        for _ in range(40):
            env.update()

        # --------------------------------------------------
        # 6. CLOSE gripper LIGHTLY (NO LIFT)
        # --------------------------------------------------
        robot.move(env, grip_pos, UPRIGHT_ORI,
                   gripper_open=False, is_trajectory=False)
        for _ in range(50):
            env.update()

        # --------------------------------------------------
        # 7. TRANSLATE WITH CONTACT (this is the key)
        # --------------------------------------------------
        end_pos = grip_pos + move_dir * distance
        end_pos[2] = grip_z

        robot.move(env, end_pos, UPRIGHT_ORI,
                   gripper_open=False, is_trajectory=False)

        for _ in range(150):
            env.update()

        # --------------------------------------------------
        # 8. RELEASE
        # --------------------------------------------------
        robot.move(env, end_pos, UPRIGHT_ORI,
                   gripper_open=True, is_trajectory=False)
        for _ in range(40):
            env.update()

        env_connection.send([TASK_COMPLETED])

    except Exception:
        logger.exception("Error during HUMAN_LIKE_PUSH")
        env_connection.send([TASK_COMPLETED])


# ============================================================
# RESET
# ============================================================
def reset_environment(env, robot):

    robot.move(
        env,
        robot.ee_start_position,
        robot.ee_start_orientation_e,
        True,
        False
    )
    for _ in range(80): env.update()

    if env.grasp_constraint:
        p.resetBaseVelocity(
            env.can_id,
            linearVelocity=[0, 0, 0],
            angularVelocity=[0, 0, 0]  # 🔥 THIS LINE IS CRITICAL
        )
        p.removeConstraint(env.grasp_constraint)

    p.resetBasePositionAndOrientation(
        env.can_id,
        env.can_pos,
        env.can_ori
    )

    env.grasp_constraint = None
    env.has_executed = False
    p.removeAllUserDebugItems()
