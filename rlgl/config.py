"""Every number in the experiment lives here.

Three groups:
  PhysicsConfig  - field, dynamics, light cycle, observation noise (the game)
  Variant        - one row of the variant table (handoff section 2.6)
  AgentConfig    - learning hyperparameters and epsilon schedules
  ProtocolConfig - episodes per phase, seeds, n_plan

Nothing in the rest of the package hard-codes a game or learning constant.
"""

from dataclasses import asdict, dataclass, field, replace
from typing import Optional, Tuple


# --------------------------------------------------------------------- game
@dataclass(frozen=True)
class PhysicsConfig:
    # field (handoff 2.1)
    field_length: float = 30.0          # finish line at y = 30
    half_width: float = 8.0             # side walls at x = +-8
    agent_size: float = 1.0             # cube edge
    n_agents: int = 10                  # 5 per team, teams alternate lanes
    spawn_half_span: float = 6.75       # spawn x in [-6.75, 6.75] -> 1.5 apart
    doll_y: float = 32.5
    # Optional inner walls in EVERY game, as (x0, x1, y0, y1). Empty = the
    # proposal's straight field. A chicane (walls blocking the left side at
    # y 6.5-7.5, then the right side at y 21.5-22.5) was piloted and dropped:
    # it needs STRAFE in base training, and with 6 actions neither learner
    # finished a single episode in 800 base episodes (NOTES.md, results/pilot_chicane/).
    chicane: Tuple[Tuple[float, float, float, float], ...] = ()

    # integration (handoff 2.2)
    dt: float = 1.0 / 30.0
    gravity: float = -15.0
    ground_z: float = 0.5
    drag: float = 5.0                   # 1/s, horizontal velocity *= (1 - drag dt)
    restitution: float = 0.5            # agent-agent bounce along the normal

    # actions (handoff 4)
    walk_accel: float = 8.0
    walk_top: float = 1.3
    run_accel: float = 16.0
    run_top: float = 2.6
    strafe_accel: float = 8.0
    strafe_top: float = 1.3
    brake_slow: float = 0.5             # BRAKE factor when |v| <= walk_top
    brake_fast: float = 0.8             # BRAKE factor when |v| >  walk_top  (option b)
    jump_speed: float = 5.0             # env-only, never chosen by learners

    # light cycle (handoff 2.3 / 2.4)
    green_mu0: float = 3.5              # midpoint of initial green range [2, 5]
    red_mu0: float = 2.75               # midpoint of initial red range [1.5, 4]
    green_halfwidth: float = 1.5
    red_halfwidth: float = 1.25
    mu_drift_sigma: float = 0.05        # per-episode random walk on both means
    mu_clip: Tuple[float, float] = (1.0, 6.0)
    duration_clip: Tuple[float, float] = (0.5, 8.0)
    turn_time: float = 0.3              # 180 deg rotation
    watch_yaw_deg: float = 90.0         # true yaw below this = doll watching
    # Speed above this while watched = out. The proposal says 0.1; see NOTES.md
    # section 2: 0.1 is not learnable in 800 episodes and the handoff's
    # "0.3 in base only" curriculum breaks every fine-tune run, so all phases
    # use 0.3. `proposal_move_tol` is kept for the pilot that documents this.
    move_tol: float = 0.3
    proposal_move_tol: float = 0.1

    # observation (handoff 2.5)
    yaw_noise_deg: float = 10.0

    # reward (proposal 3.5)
    r_finish: float = 100.0
    r_eliminated: float = -100.0
    r_step: float = -0.1
    r_cell: float = 1.0                 # per NEW forward cell (max floor(progress) grows)
    # "y": progress = y (the proposal). "path": progress = field_length minus the
    # shortest walk left around the walls, so strafing toward an opening counts.
    # Identical to "y" on a map without inner walls.
    progress: str = "y"

    # Second-grid options, off by default so the first grid reproduces (NOTES section 7).
    # r_timeout: reward when time runs out; nonzero also makes a timeout terminal.
    # late_pace: if > 0, agents observe one bit, "finishing in time now needs an average
    #   speed above late_pace (m/s)", which doubles the state table.
    # matched_light: the light depends only on (seed, episode), not on map or mode.
    r_timeout: float = 0.0
    late_pace: float = 0.0
    matched_light: bool = False

    # bookkeeping for elimination causes (handoff 8)
    cause_window: float = 0.5           # seconds


# ----------------------------------------------------------------- variants
@dataclass(frozen=True)
class Variant:
    """One game variant. Base game = all defaults."""
    name: str = "base"
    kind: str = "base"                  # base | reward | dynamics | geometry | both
    time_mult: float = 2.0              # max_time = time_mult * T_script
    ice_band: Optional[Tuple[float, float]] = None
    ice_drag: float = 1.0
    ice_brake: float = 0.9
    ice_hidden: bool = False            # agents are not told they are on ice
    bridge: bool = False
    bridge_y: Tuple[float, float] = (14.0, 16.0)
    bridge_gap_half: float = 1.5        # opening is |x| <= 1.5 (3 units)

    @property
    def strafe_enabled(self):
        """STRAFE needed by the variant itself (the chicane enables it everywhere)."""
        return self.bridge


BASE = Variant()
# Extra control (not in the handoff's 9): fine-tune / scratch on the UNCHANGED
# base game. Separates "a new phase with epsilon restarted at 0.1" from the
# effect of each actual change.
CONTROL = Variant("CONTROL", "control")
VARIANTS = (
    Variant("T1.0", "reward", time_mult=1.0),
    Variant("T1.25", "reward", time_mult=1.25),
    Variant("T1.5", "reward", time_mult=1.5),
    Variant("T3.0", "reward", time_mult=3.0),
    # ice slipperiness sweep, middle band. BRAKE factor 0.5 / 0.6 / 0.7 / 0.9
    # (ICE-mid). Scripted finish rate (no drift): 0.80 / 0.72 / 0.06 / 0.01 -
    # ice drag 1/s instead of 5/s means coasting, so even 0.5 is harder than
    # normal ground. 0.8 was dropped: it behaves like 0.9.
    Variant("ICE-mid-0.5", "dynamics", ice_band=(12.0, 18.0), ice_brake=0.5),
    Variant("ICE-mid-0.6", "dynamics", ice_band=(12.0, 18.0), ice_brake=0.6),
    Variant("ICE-mid-0.7", "dynamics", ice_band=(12.0, 18.0), ice_brake=0.7),
    Variant("ICE-mid", "dynamics", ice_band=(12.0, 18.0)),
    Variant("ICE-early", "dynamics", ice_band=(3.0, 9.0)),
    Variant("ICE-late", "dynamics", ice_band=(21.0, 27.0)),
    # bridge sweep: 9 m gap (the six inner lanes walk straight through, the
    # four outer lanes must strafe) and the original 3 m gap
    Variant("BRIDGE-wide", "geometry", bridge=True, bridge_gap_half=4.5),
    Variant("BRIDGE", "geometry", bridge=True),
    Variant("ICE+BRIDGE", "both", ice_band=(12.0, 18.0), bridge=True),
)
GRID_VARIANTS = (CONTROL,) + VARIANTS
# Same ice as ICE-mid-0.6, but the surface flag stays 0: old experience is now wrong.
EXTRA_VARIANTS = (
    Variant("HIDDEN-ICE-0.6", "dynamics", ice_band=(12.0, 18.0), ice_brake=0.6, ice_hidden=True),
    Variant("HIDDEN-ICE-0.9", "dynamics", ice_band=(12.0, 18.0), ice_brake=0.9, ice_hidden=True),
)
VARIANT_BY_NAME = {v.name: v for v in (BASE,) + GRID_VARIANTS + EXTRA_VARIANTS}


# ------------------------------------------------------------------- agents
@dataclass(frozen=True)
class EpsSchedule:
    start: float
    end: float
    frac: float                         # fraction of the phase spent decaying
    n_episodes: int

    def __call__(self, ep):
        """epsilon for 0-based episode index ep."""
        decay = max(1, int(round(self.frac * self.n_episodes)))
        if ep >= decay:
            return self.end
        return self.start + (self.end - self.start) * ep / decay


@dataclass(frozen=True)
class AgentConfig:
    alpha: float = 0.1
    gamma: float = 0.98
    n_plan: int = 10
    # Initial Q. Not fixed by the proposal. Every step costs -0.1, so the
    # value of standing still forever is -0.1 / (1 - 0.98) = -5. Starting at 0
    # makes every UNTRIED action look better than a tried safe one, and in a
    # red-light state the untried actions are WALK and RUN (= death). Starting
    # just below -5 makes a tried STILL/BRAKE beat an untried move.
    q_init: float = -6.0
    # handoff 7: which exploration rule is used. "uniform" is the proposal as
    # written; "obs_conditioned" is fallback 1 (explore only when the agent's
    # own noisy yaw says the doll is facing away).
    exploration: str = "obs_conditioned"
    explore_yaw_min: float = 120.0
    # Pilot options (results/pilot_horizon/), off by default.
    # act_every: physics steps each decision is held for (1 = decide at 30 Hz).
    # strafe_from_walk: when tables are loaded into a STRAFE variant, start the
    # STRAFE columns at the learned WALK values instead of q_init.
    act_every: int = 1
    strafe_from_walk: bool = False
    eps_base: Tuple[float, float, float] = (0.3, 0.02, 0.7)
    eps_ft: Tuple[float, float, float] = (0.1, 0.02, 0.4)
    eps_scratch: Tuple[float, float, float] = (0.3, 0.02, 0.7)


# ----------------------------------------------------------------- protocol
@dataclass(frozen=True)
class ProtocolConfig:
    seeds: int = 5
    episodes_base: int = 800
    episodes_ft: int = 800
    scripted_episodes: int = 100
    tscript_episodes: int = 200
    checkpoint_every: int = 100
    exam_every: int = 0                 # > 0: frozen exam before training and every N episodes
    exam_episodes: int = 20
    recover_window: int = 25
    recover_frac: float = 0.9
    replay_seed: int = 0                # seed whose episodes are recorded for the video
    # episodes (1-based) recorded as replays for the video, per phase
    replay_base: Tuple[int, ...] = (1, 25, 100, 200, 400, 600, 800)
    replay_ft: Tuple[int, ...] = (1, 2, 10, 25, 50, 100, 200, 400, 600, 800)
    replay_scratch: Tuple[int, ...] = (1, 100, 400, 800)


@dataclass(frozen=True)
class Config:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)

    def to_dict(self):
        return asdict(self)

    def with_agent(self, **kw):
        return replace(self, agent=replace(self.agent, **kw))

    def with_protocol(self, **kw):
        return replace(self, protocol=replace(self.protocol, **kw))

    def with_physics(self, **kw):
        return replace(self, physics=replace(self.physics, **kw))


def config_from_dict(d):
    p = dict(d["physics"])
    for k in ("mu_clip", "duration_clip"):
        p[k] = tuple(p[k])
    p["chicane"] = tuple(tuple(w) for w in p.get("chicane", ()))
    a = dict(d["agent"])
    for k in ("eps_base", "eps_ft", "eps_scratch"):
        a[k] = tuple(a[k])
    pr = dict(d["protocol"])
    for k in ("replay_base", "replay_ft", "replay_scratch"):
        pr[k] = tuple(pr[k])
    return Config(PhysicsConfig(**p), AgentConfig(**a), ProtocolConfig(**pr))


# --------------------------------------------------------------------- seeds
def agent_seed(run_seed, agent_index):
    """handoff 6: seed = run_seed * 100 + agent_index."""
    return run_seed * 100 + agent_index


def env_seed(run_seed, tag):
    """Env stream for one run. tag separates base / variants / scratch so two
    runs of the same seed never share a light schedule by accident, while the
    whole thing stays a deterministic function of run_seed."""
    return [int(run_seed), 7_000_003, sum(ord(c) * (i + 1) for i, c in enumerate(tag))]
