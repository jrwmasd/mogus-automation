"""Profile (YAML) schema. Settings and lobby fields are added in M4/M5."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")   # a misspelt or misplaced key is an error


class LaunchConfig(_Strict):
    stagger_seconds: float = Field(10.0, ge=0)
    boot_timeout_seconds: float = Field(180.0, gt=0)
    app_timeout_seconds: float = Field(60.0, gt=0)
    retries: int = Field(1, ge=0, le=3)   # relaunch a crashed/stalled instance this many times
    close_ads: bool = True
    resolution: tuple[int, int, int] = (1600, 900, 240)


class LayoutConfig(_Strict):
    enabled: bool = True                          # tile windows after `launch`
    columns: int | None = Field(None, ge=1, le=4)  # None = pick the biggest game view
    gap: int = Field(0, ge=0)                     # pixels between windows
    align: Literal["left", "center", "right"] = "center"


class LobbyConfig(_Strict):
    game_type: Literal["classic", "hide_n_seek"] = "classic"
    map: Literal["skeld", "mira", "polus", "airship", "fungle"] = "skeld"
    capacity: int = Field(15, ge=4, le=15)
    tag: Literal["none", "beginner", "intermediate", "expert"] = "none"
    public: bool = True          # anyone can find and join the lobby; False = code only
    mode: Literal["online", "local"] = "online"   # local: PLAY > LOCAL, on your own network only


Pct = Field(None, ge=0, le=100)


class AccountSettings(_Strict):
    """Per-account settings (gear menu). Leave a key out to keep the account's current value."""
    controls: Literal["joystick", "touch"] | None = None
    joystick_size: float | None = Pct
    sfx_volume: float | None = Pct
    music_volume: float | None = Pct
    censor_chat: bool | None = None
    friend_invites: bool | None = None
    colorblind_text: bool | None = None
    screen_shake: bool | None = None


class GameOptions(_Strict):
    """Host game options (lobby EDIT > Game Settings). Leave a key out to keep its value."""
    impostors: int | None = Field(None, ge=1, le=3)
    kill_cooldown: float | None = Field(None, ge=10, le=60)
    impostor_vision: float | None = Field(None, ge=0.25, le=5)
    kill_distance: Literal["short", "medium", "long"] | None = None
    player_speed: float | None = Field(None, ge=0.5, le=3)
    crewmate_vision: float | None = Field(None, ge=0.25, le=5)
    emergency_meetings: int | None = Field(None, ge=0, le=9)
    emergency_cooldown: float | None = Field(None, ge=0, le=60)
    discussion_time: float | None = Field(None, ge=0, le=120)
    voting_time: float | None = Field(None, ge=0, le=300)
    anonymous_votes: bool | None = None
    confirm_ejects: bool | None = None
    task_bar_updates: Literal["always", "meetings", "never"] | None = None
    common_tasks: int | None = Field(None, ge=0, le=2)
    long_tasks: int | None = Field(None, ge=0, le=3)
    short_tasks: int | None = Field(None, ge=0, le=5)
    visual_tasks: bool | None = None


class Profile(_Strict):
    ldplayer_dir: Path = Path(r"C:\LDPlayer\LDPlayer14")
    package: str = "com.innersloth.spacemafia"
    instances: list[int] = Field(default_factory=lambda: [0, 1, 2, 3], min_length=1)
    host_index: int = 0
    launch: LaunchConfig = LaunchConfig()
    layout: LayoutConfig = LayoutConfig()
    lobby: LobbyConfig = LobbyConfig()
    account: AccountSettings = AccountSettings()          # applied to every instance
    overrides: dict[int, AccountSettings] = Field(default_factory=dict)   # per instance
    game_options: GameOptions = GameOptions()             # host only

    def account_for(self, index: int) -> AccountSettings:
        merged = self.account.model_dump(exclude_none=True)
        if index in self.overrides:
            merged |= self.overrides[index].model_dump(exclude_none=True)
        return AccountSettings.model_validate(merged)

    @model_validator(mode="after")
    def _host_in_instances(self) -> "Profile":
        if self.host_index not in self.instances:
            raise ValueError(f"host_index {self.host_index} is not in instances {self.instances}")
        if len(set(self.instances)) != len(self.instances):
            raise ValueError("instances contains duplicates")
        if self.lobby.capacity < len(self.instances):
            raise ValueError(f"lobby.capacity {self.lobby.capacity} is smaller than the "
                             f"{len(self.instances)} instances that will join")
        return self


def load_profile(path: str | Path) -> Profile:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return Profile.model_validate(data)
