from abc import abstractmethod
from pyftg.models.frame_data import FrameData, CharacterData, AttackData
from loguru import logger


class BasePrompt:
    def __init__(self):
        pass

    @abstractmethod
    def generate_prompt(
            self, frame_data: FrameData, player: bool, reward: float
    ) -> str:
        pass


class CustomPromptGenerator(BasePrompt):
    def __init__(self):
        super().__init__()

    def _digit_split(self, val: int, num_digits: int, include_sign: bool = False) -> str:
        """
        Converts an integer into space-separated digits with rigid consistency matching the training data.
        """
        sign_prefix = ""
        if include_sign:
            sign_prefix = "- " if val < 0 else "+ "

        abs_val = abs(val)
        target_digits = 2 if num_digits == 3 else num_digits

        val_str = str(abs_val)
        if len(val_str) > target_digits:
            val_str = val_str[:target_digits]
        else:
            val_str = val_str.zfill(target_digits)

        return sign_prefix + " ".join(val_str)

    def generate_prompt(
            self, frame_data: FrameData, player: bool, reward: float
    ) -> str:
        s_char = frame_data.get_character(player)
        o_char = frame_data.get_character(not player)

        o_projectiles = frame_data.get_projectiles_by_player(not player)

        has_proj = 0
        proj_vx, proj_vy = 0, 0
        proj_top, proj_left, proj_bot, proj_right = 0, 0, 0, 0

        if o_projectiles:
            p = o_projectiles[0]
            proj_vx = p.speed_x
            proj_vy = p.speed_y
            proj_top = p.current_hit_area.top
            proj_left = p.current_hit_area.left
            proj_bot = p.current_hit_area.bottom
            proj_right = p.current_hit_area.right

            if any(v != 0 for v in [proj_vx, proj_vy, proj_top, proj_left, proj_bot, proj_right]):
                has_proj = 1

        dist_x = abs(s_char.left - o_char.left)
        dist_y = abs(s_char.top - o_char.top)

        token_segments = [
            f"S_FRAME {self._digit_split(s_char.remaining_frame, 2, False)}",
            f"S_HP {self._digit_split(s_char.hp, 2, False)}",
            f"S_ACTION {s_char.action.name}",
            f"S_STATE {s_char.state.name}",
            f"S_POS_TOP {self._digit_split(s_char.top, 2, False)}",
            f"S_POS_LEFT {self._digit_split(s_char.left, 2, False)}",
            f"S_POS_BOT {self._digit_split(s_char.bottom, 2, False)}",
            f"S_POS_RIGHT {self._digit_split(s_char.right, 2, False)}",
            f"S_VX {self._digit_split(s_char.speed_x, 2, True)}",
            f"S_VY {self._digit_split(s_char.speed_y, 2, True)}",
            f"S_ENERGY {self._digit_split(s_char.energy, 2, False)}",

            f"O_FRAME {self._digit_split(o_char.remaining_frame, 2, False)}",
            f"O_HP {self._digit_split(o_char.hp, 2, False)}",
            f"O_ACTION {o_char.action.name}",
            f"O_STATE {o_char.state.name}",
            f"O_POS_TOP {self._digit_split(o_char.top, 2, False)}",
            f"O_POS_LEFT {self._digit_split(o_char.left, 2, False)}",
            f"O_POS_BOT {self._digit_split(o_char.bottom, 2, False)}",
            f"O_POS_RIGHT {self._digit_split(o_char.right, 2, False)}",
            f"O_VX {self._digit_split(o_char.speed_x, 2, True)}",
            f"O_VY {self._digit_split(o_char.speed_y, 2, True)}",
            f"O_ENERGY {self._digit_split(o_char.energy, 2, False)}",

            f"DIST_X {self._digit_split(dist_x, 2, False)}",
            f"DIST_Y {self._digit_split(dist_y, 2, False)}",

            f"HAS_PROJ {has_proj}",
            f"PROJ_VX {self._digit_split(proj_vx, 2, True)}",
            f"PROJ_VY {self._digit_split(proj_vy, 2, True)}",
            f"PROJ_TOP {self._digit_split(proj_top, 2, False)}",
            f"PROJ_LEFT {self._digit_split(proj_left, 2, True)}",
            f"PROJ_BOT {self._digit_split(proj_bot, 2, False)}",
            f"PROJ_RIGHT {self._digit_split(proj_right, 2, False)}",
        ]

        return " ".join(token_segments)