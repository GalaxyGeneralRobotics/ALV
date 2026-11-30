LEG_L = [0, 1, 2, 3, 4, 5]
LEG_R = [6, 7, 8, 9, 10, 11]
WAIST = [12, 13, 14]
ARM_L = [15, 16, 17, 18, 19, 20, 21]
ARM_R = [22, 23, 24, 25, 26, 27, 28]
LOWER_JOINTS = LEG_L + LEG_R
UPPER_JOINTS = WAIST + ARM_L + ARM_R

KPT_LOWER = [0, 1, 2, 3, 4, 5, 6]
KPT_UPPER = [7, 8, 9, 10, 11, 12, 13]

REQUIRED_KEYS = [
    "qpos",
    "qvel",
    "kpt2gv_pose",
    "kpt_cvel_in_gv",
    "gv_vel",
    "gv2wrd_pose",
    "foot_contact",
]

STREAMS = ["root", "lower", "upper", "contact"]
