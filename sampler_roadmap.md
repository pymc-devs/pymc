# Roadmap

This document specifies the planned architecture for refactoring `pymc.sample` around a small set of public, typed components:

- steps, with their states and compiled bundles;
- initialization strategies;
- adaptation schedules;
- samplers, which run a whole algorithm, and runners, which decide where PyMC's samplers run their chains;
- the output path to storage and monitors.

It is written for three audiences, and has one part for each:

- **[Part I: Using PyMC](#part-i-using-pymc)** is for people who call `pymc.sample`.
- **[Part II: Writing a step or a sampler](#part-ii-writing-a-step-or-a-sampler)** is for people who write their own sampling algorithms and want PyMC to run them.
- **[Part III: Inside PyMC](#part-iii-inside-pymc)** is for PyMC's maintainers: the milestones, and the design of every component.

Each part can be read on its own, so some content appears in more than one, at the depth its readers need. The document ends with the open questions and the naming of its two central abstractions.

**Status:** design draft. All code is pseudocode.

## The three parts

| Part | For | What it covers | Delivered in |
|---|---|---|---|
| [I. Using PyMC](#part-i-using-pymc) | people who call `pymc.sample` | the `pymc.sample` signature, with the algorithm and all its settings in `sampler=`; non-blocking sampling; checkpoints, resuming and extending a run; storage and monitoring; setting up a run and starting it separately | M3 (storage and monitors), M4 (the rest), M6 (SMC) |
| [II. Writing a step or a sampler](#part-ii-writing-a-step-or-a-sampler) | authors of sampling libraries, such as nutpie, numpyro, blackjax and pymc-bart | the `Step` and `Sampler` contracts, entry points, versioning the extension API, the conformance kit | M0 (contracts), M5 (plugins), M8 (guide and pymc-bart) |
| [III. Inside PyMC](#part-iii-inside-pymc) | PyMC's maintainers | the milestones, and the components: steps and their states, compiled bundles, initialization, adapters and schedules, checkpoints, storage, monitors, samplers and runners, cross-chain communication, SMC | M0–M7 |

The milestones are in [Concrete plan and internal milestones](#concrete-plan-and-internal-milestones), at the start of Part III.

### I. Using PyMC

`pymc.sample` still blocks and returns a `DataTree`, as today. What changes:

- **The algorithm and all its settings go in `sampler=`.** The step, the initialization, with its initial values, and the adaptation schedule belong to the algorithm, so they are its sampler's settings, not `pymc.sample`'s. MCMC with PyMC's steps, SMC and external libraries all take the same form. `pymc.sample` keeps the settings that every algorithm shares, such as `draws`, `chains` and `random_seed`, and the output: storage and monitors.
- **Sampling can run in the background.** `start_sampling` takes the same arguments and returns a handle at once, with progress, pause, resume, stop, cancel and checkpoint. `sample_async` awaits it.
- **Runs can be checkpointed, resumed and extended:** after a stop, after a crash, from a returned `DataTree`, and with more draws once a run has finished. PyMC's samplers checkpoint, and so does any library's sampler that implements it.
- **Storage and monitors are objects**, passed as `storage=` and `monitor=`, instead of `trace`, `idata_kwargs` and `callback`. In a batch job, progress goes to a file.
- **A run can be set up and started separately.** Setup compiles the model and initializes the chains. What it built can then be inspected, plotted or changed before the run starts, for example nutpie's compiled model.

```python
dt = pm.sample(1000, chains=4, sampler=pm.StepSampler(step=pm.NUTS(target_accept=0.9)))
dt = pm.sample(2000, sampler=pm.SMCSampler(kernel=IMH()))
dt = pm.sample(1000, sampler=NutpieSampler(), storage=ZarrStorage("run.zarr"))

prepared = pm.setup_sampling(1000, sampler="nutpie")          # compiles and initializes; nothing runs yet
handle = prepared.start()                                     # runs in the background
dt = handle.result()
```

Existing code keeps working: the arguments that move are translated, with a deprecation warning, until they are removed.

### II. Writing a step or a sampler

A library provides one of two things, in its own package:

- **A `Step`**: one transition, which PyMC's samplers run with PyMC's initialization, adaptation, checkpoints and worker processes. pymc-bart's tree sampler will be the first (M8).
- **A `Sampler`**: a whole run, its setup and its loop, such as nutpie's in Rust. It can use PyMC's compilation, initialization, storage and monitors, and it can bring its own instead: nutpie can write to its own storage, and blackjax shows its own progress bar.

It registers them under an entry point, so `pymc.sample(sampler="nutpie")` finds them with no change to PyMC. The contracts are versioned separately from PyMC's releases (`pymc.api.API_VERSION`), and a conformance kit tells authors whether their implementation honours them.

### III. Inside PyMC

Today, the step methods hold their compiled functions and their tuning, `pymc.sample` hard-codes its samplers and storage, and SMC has its own machinery. The refactor splits this into components that each do one thing:

- **Steps** make transitions. Their states hold everything that changes, RNG included, so a run can be checkpointed and resumed bitwise.
- **Compiled bundles** hold the model's compiled functions, separately from the steps.
- **Initialization strategies, adapters and schedules** replace the `init=` strings and the adaptation hard-wired into the step methods.
- **Samplers** run a whole algorithm: PyMC's `StepSampler` runs steps in one canonical loop, and `SMCSampler` runs SMC. **Runners** run their chains, in the calling thread or in worker processes.
- **Chain recorders** send the draws to storage and the events to monitors, the same way for every sampler.
- **A `comm`** lets the chains of a population step, such as DE-MC or ChEES, exchange values.

The work is split into milestones, M0 to M8, each of which leaves `main` releasable.

## What we gain

### For users of PyMC

#### Initialization and adaptation that compose and are validated

Today, `init="jitter+adapt_full"` fuses an initialization method and an adaptation scheme into one string, and adaptation is hard-wired inside `BaseHMC.astep` and `QuadPotentialDiagAdapt.update`.

In the new design, initialization strategies, adapters and phases are separate objects. A schedule such as diagonal -> strongly regularized dense -> full dense is just a list of phases. These combinations are rejected before sampling starts whenever:

- an adapter targets a parameter the step doesn't have.
- an adapter reads a signal the step doesn't emit.
- adaptation is left running during recorded draws without a validity guarantee.

#### Validated arguments

Each step declares:

- the typed state it carries.
- the compiled bundle it needs.
- the parameters it exposes for tuning.
- the space it works in: transformed or not, gradient-based or not, continuous or discrete.

Steps and samplers take their configuration as typed constructor arguments, and **a setting that the chosen step or sampler can't use raises**. It is never ignored, and never only warned about. Examples: `cores=4` with `InlineRunner` and four chains, `tune=` with `SMCSampler`, which doesn't tune, `backend="jax"` with a sampler that only compiles with numba. A sampler that runs its own warmup doesn't even have a `schedule` setting.

A mismatch is an error at setup, not NaNs or divergences halfway through a run.

#### A `pymc.sample` that stops growing

New functionality arrives as components (`sampler`, `storage`, `monitor`) instead of more keyword arguments. Everything that belongs to the algorithm, such as the step, the initialization and the adaptation schedule, is a setting of its sampler, so a new algorithm brings its settings with it. The existing arguments that a component supersedes are deprecated: during the deprecation period they are translated into components with a warning naming the replacement, and then they are removed. What stays is a small set of settings that every algorithm shares, such as `draws`, `chains` and `random_seed`.

#### SMC like any other sampler

SMC becomes a sampler of its own, `SMCSampler`, passed as `sampler=` like PyMC's MCMC or an external library's. It shares PyMC's worker processes, storage, monitors and checkpoints, so SMC runs can be stopped and resumed. `sample_smc` becomes a wrapper around it.

#### Non-blocking sampling, with `pymc.sample` still blocking

`pymc.sample` keeps its current behaviour: it blocks until sampling finishes and returns the same kind of result as today, a `DataTree`.

The non-blocking alternative is `start_sampling`. It takes the same arguments and immediately returns a `RunHandle`, which offers progress, pause, resume, graceful stop, cancel and checkpoint. `sample_async` awaits the same handle.

One handle type covers both PyMC's samplers and external ones, and each sampler declares which controls it supports.

#### Better monitoring, and resumable sampling

Step states are explicit, serializable and self-contained, RNG included. Every storage persists them, so a run can be resumed later: after a deliberate stop, from a returned `DataTree`, or after a crash, from the last checkpoint in durable storage.

Monitors receive typed events and declared statistics instead of per-step callbacks. Progress display and logging become pluggable, and stopping early, for example at an ESS target, is a stop condition of the schedule. In a non-interactive session, such as a batch job, the default monitor writes progress to a file instead of drawing a progress bar nobody sees.

### For authors of steps and samplers

#### An extension path that needs no change to PyMC

A developer can write any of these in their own package:

- a `Step`: one transition, which PyMC's samplers run;
- an `Adapter`: a way of tuning a step's parameters during warmup, for the package's own steps or for PyMC's, such as a new mass-matrix adaptation for NUTS;
- a `Sampler`: the setup and the whole loop of a run, such as an external library's. It can use PyMC's compilation, initialization, storage and monitors, where it doesn't bring its own.

They declare an entry point in their own package like:

```toml
[project.entry-points."pymc.samplers"]
my_package = "my_package.pymc_adapter:MyPackageSampler"

[project.entry-points."pymc.steps"]
my_package-step = "my_package.pymc_adapter:MyPackageStep"

[project.entry-points."pymc.adapters"]
my_package-adapter = "my_package.pymc_adapter:MyPackageAdapter"
```

and `pymc.sample(..., sampler="my_package")` runs it.

Steps and adapters are passed as objects, as in `StepSampler(step=MyPackageStep(), schedule=...)` with `MyPackageAdapter()` in one of the schedule's phases, so using them needs no entry point. Their entry points let PyMC find their classes by name when it resumes a run that used them (see [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)).

As a result:

- PyMC no longer hard-codes `nuts_sampler: Literal["pymc", "nutpie", "numpyro", "blackjax"]`.
- Integration code stops accumulating in `pymc/sampling/mcmc.py`.
- A conformance kit tells authors whether their implementation honours the contracts.

This gives us something completely new: **a way for the community to build their own PyMC sampling extensions, and use our models without having to write any translation code**. It's almost as numpy's array interface that lets other libraries define their concrete backends.

### Inside PyMC

#### Cross-chain methods as first-class citizens

ChEES-style pooled adaptation, ensemble samplers and tempering share one population contract with explicit collective communication. This replaces the $O(\text{chains}^2)$ broadcast in `PopulationStepper`. SMC becomes a sampler of its own, `SMCSampler`, which shares PyMC's runners, storage, monitors and checkpoints. This replaces `pymc.smc`'s separate machinery, and makes SMC runs resumable.

### Out of scope for now

- Thread-based samplers. v1 parallelism is process-based; see [Threads: not supported in v1](#threads-not-supported-in-v1).
- Compound steps that mix chain-level and population-level steps.
- Loops lowered to JAX or numba. The design leaves room for them; see [Lowering the loop to an accelerated language](#lowering-the-loop-to-an-accelerated-language-future).
- Splitting one SMC run's particles across workers. `SMCSampler` runs each chain in one process, as today; see [SMC](#smc).
- blackjax's kernels as `Step`s. In v1, `BlackjaxSampler` runs its whole loop, as `nuts_sampler="blackjax"` does today. Its kernels could later run as steps, in a step sampler that loops in JAX; see [Plugins](#what-an-external-library-provides).
- Steps that change the model during a run. The contracts don't rule them out; see [Models that change during a run](#models-that-change-during-a-run).
- **Automatic, model-tuned step assignment.** This would be an expert system that recognizes patterns in a model (conjugate priors, rewritable structure, blocks with a specialized Gibbs update) and builds a step tuned to that model. Users compose steps by hand, as they do today. Such a system would sit where `assign_steps` sits and return an ordinary `CompoundStep`, so nothing downstream would change.

## Background

### Discussed in person

In the in person meeting we had agreed on a very crude restructure of what we wanted from `pymc.sample`. I'll copy over verbatim and then try to summarize it into what I interpret are the main points:

```python
# Instantiate a Sampler object
sampler = pm.nuts.sample(target_accept=0.9, draws=200)  # Not this
pm.nuts(target_accept=0.9).sample(draws=200)  # This. There should be no extra **kwargs in sample

# ---
# Migrate sampler arguments into sampler and away from sample
pm.sample(draws=200, target_accept=0.9)   # TODAY
pm.sample(sampler=pm.nuts(target_accept=0.9), draws=200)  # Migrate towards this

# ---
# Backends and argument forwarding
pm.sample_prior_predictive(backend="jax")
pm.sample(backend="jax")
pm.sample_posterior_predictive(backend="jax")

# Maybe also a special blocking behavior?
def sample(
    *,
    model=None,
    sampler=None,
    random_seed,
    tune,
    init: InitialStrategy,
    draws,
    chains,
    cores,
    blas_cores,
    monitor = ProgressBar(
        initial_status_update=True,
        final_status_update=True,
    ),
    backend: str,
    storage = MemoryStorage(
        var_names=None,
        discard_tune=True,
    ),
    blocking: bool = True,
):
    if sampler is None:
        sampler = pm.NUTS or pm.StepSampler(...)
    future = sampler.sample(**kwargs)
    if blocking:
        return await future
    else:
        return future

# ---
# how do we resume sampling

with pm.Model():
  ...

  # Not this
  sampler = pm.nuts()
  tuned_sampler = sampler.tune(chains=4)
  draws = tuned_sampler.resume()

# ---

  # Not this
  sampler = pm.nuts()
  dt, tuned_sampler = pm.sample(tune=500, sampler=sampler, return_sampler_state=True)
  pm.sample(sampler=tuned_sampler)

# ---

  # This, we later decide if we need some return_sampler_state kwarg or if't over-engineered
  # By default all samplers encode the last-state meta-data they need to resume sampling
  dt = pm.sample()
  sampler = pm.sampler_from_dt(dt)
  pm.sample(sampler=sampler)  # does tune=None become tune=0

# ---
# Storage
pm.sample(
    idata_kwargs =  # Not this
)

posterior = pm.sample( # This
    storage=pm.trace.DataTree(**idata_kwargs),
    storage=pm.trace.Zarr(**zarr_kwargs),
)

# ---
# Logging and monitoring
MyProtocol:
  def monitor(self, chain_idx, trace, step_state):
      logging.logger()  # or whatever
      ...

pm.sample(monitor="progressbar" | MonitorProtcol):
```

### Intended goals

- Create a `Sampler` object that is capable of running the MCMC sampling process
- Forward arguments into `Sampler` creation so that `Sampler.sample` then uses no extra `**kwargs` and accepts almost the same signature as `pymc.sample`
- Potentially enable blocking and non blocking sampling
- Enable ability to resume sampling from a partial trace that is held in some kind of storage.
- Define a `Storage` contract that enables the previous point, and have the `Storage` initialization outside of `sample`.
- I suppose, that `pymc.sample` will still have to create a default `Storage` when the user provides none.
- Add a `Monitor` protocol that can be used as the progress monitor. This could be the progress bar that we have or something else.

### High level overview of my proposal

I want to try and tackle all of these points and in order to do so, I tried to go into the potential consequences for different implementation choices.

- **`Sampler` objects**: currently we have no formal `Sampler` contract. We have serial sampling, parallel sampling, SMC and then external samplers, all in `pymc.sampling`. All implement their own protocol of how draws are created, logged and written to storage. The ideal implementation would house all of these under shared contracts and make it easier for external libraries to add their own samplers to be used.
- **`Step` objects**: currently, we have some `Step` methods, like the built in `NUTS`, but then these get conflated with external libraries running NUTS variants (like nutpie or blackjax). If we want to create `Sampler` objects with a uniform contract, we will also have to create a new `Step` object contract. Just to be clear, the `Step` objects define the kernels that do the MCMC transitions.
- **Adaptation and initialization**: we currently have some `init` that are `Step` specific, and hard to make compatible with other samplers. Ideally, we should separate the adaptation, and initialization strategies from the `Step` objects, so that custom init-adapt patterns can be used with ease. There will still be limitations for external samplers, and for `Step` objects that can handle a subset of adaptation methods, but this might be cleaner than subclassing `Potential`s, as needs to be done today.
- **Storage and Monitor**: these objects will have to work with the `Sampler` objects because they control the MCMC flow of information, and they will have to be responsible for writting and logging. That means that `Storage` and `Monitor` should also expose a consistent API for use.
- **Non blocking and asynchronous behavior**: external samplers might have non blocking sampling, but our builtin ones do not. If we want to enable this functionality we will have to think through how the `Sampler` will instantiate concurrency, background work and communication. The simplest case will be independent chain sampling (e.g. NUTS), where each chain could run in isolation. The next case would be population sampling (e.g. SMC or `DEMetropolis` like step methods) where chains can communicate information with each other at each step and take steps as a whole. These two kinds of sampling will have to be distinguished and reconciled under a uniform API.
- **Compiled bundles separate from stateless `Step` objects**: our current `Step` objects are linked to the model object and compiled `logp` or `dlogp` callables, making them stateful and tightly linked to models. Ideally, we would have the `Step` methods be stateless, have the step method specific attribute values travel in a separate `State` object, and then have another object that holds all the compiled model objects. This separation will make it easier for external libraries to conform to the API and just implement the pieces that they need.
- **Resuming sampling**: If the `Step` methods are stateless and only need an external `State` object and compiled bundle, loading these from some `Storage` unit will enable the `Sampler` to resume from a previous place. We will have to reconcile this with `Adapatation` and `Initialization` phases if they are separate objects, but that's something doable.
- **Storage**: Still need to plan their API better, but they should expose some methods to be able to work in tandem with the new `Sampler` objects. The requirement is that all `Storage` objects should be capable of storing some representation of the `Sampler`'s `State` object so that resuming sampling is possible.
- **Monitor**: Still need to plan their API better, but they should expose some methods to be able to work in tandem with the new `Sampler` objects. The requirement is that there needs to be at least one monitor that can work in non-interactive systems.

# Part I: Using PyMC

This part is for people who call `pymc.sample`. It describes what they write, what changes from today, and what they can do that they can't today: run in the background, checkpoint, resume and extend runs, choose storage and monitors, and set up a run before starting it. The design of each component is in [Part III](#part-iii-inside-pymc), and this part links to it.

The examples call the returned `DataTree` `dt`, as ArviZ 1.0's migration guide does, rather than `idata`, which named an `InferenceData`.

## `pymc.sample`

### Backwards compatibility

**What stays the same**

- **`pymc.sample` is blocking and synchronous.** It returns when sampling has finished, with no event loop or handle involved, and Ctrl+C stops the run as it does today.
- **It returns the same kind of result as today:** a `DataTree`, the storage's `result()`. A storage passed as `storage=` is filled in place, so a user who wants the storage object keeps a reference to it (see [Storage](#storage)). Every storage subclasses one `Storage` base class and meets one contract, so code that consumes the result doesn't depend on which storage produced it.

**What changes**

- **Arguments that a component supersedes are deprecated.** Examples: `nuts_sampler` (now `sampler`), `trace` and `idata_kwargs` (now `storage`), `callback` (now `monitor`), the algorithm's `step`, `init` and `initvals` (now settings of the sampler, `StepSampler(step=..., init=..., initvals=...)`), and step keyword arguments such as `target_accept` (now the step's constructor). [What happens to each existing argument](#what-happens-to-each-existing-argument) lists them all.
- **During the deprecation period**, one translation function turns them into components and emits a `FutureWarning` naming the replacement. After that they are removed.
- **`return_inferencedata=False` goes away** together with the arguments that select it. `MultiTrace` is no longer returned to users, but it stays inside: the in-memory and mcbackend storages merge their chains in one, as `pymc.sample` does today (see [Storage](#storage)).

**What is checked**

- **Adding the new names can't break existing code.** Today an unrecognised keyword ends up in `step_kwargs`, and `assign_step_methods` raises `ValueError` for it (`pymc/sampling/mcmc.py:239-250`). So no working code passes any of the new names.
- **Disagreement is an error.** Passing an argument together with the component that supersedes it fails when they disagree, for example `cores=4` with `sampler=StepSampler(runner=ProcessRunner(cores=2))`. Passing a deprecated `step=`, `init=` or `initvals=` together with `sampler=` also raises.
- **A setting the chosen step or sampler can't use raises** (see [Validated arguments](#validated-arguments)). The translation function decides once which component each setting goes to. Each sampler declares which arguments it uses (`accepts`), and `start_sampling` rejects the rest before setup (see [The sampler contract](#the-sampler-contract)).

### Signature

```python
def sample(
    draws: int = 1000,
    *,
    tune: int | None = None,                   # None → each step's default, as today
    chains: int | None = None,
    cores: int | None = None,                  # the most chains run at once; chooses PyMC's runner
    random_seed: RandomState = None,
    progressbar: bool | ProgressBarOptions = True,   # shorthand for the default monitors
    model: Model | None = None,
    sampler: Sampler | str | None = None,      # the algorithm, with all its settings; None → StepSampler()
    storage: Storage | None = None,
    monitor: Monitor | Sequence[Monitor] | None = None,
    model_transform: Callable[[Model], Model] | None = None,
    backend: str | None = None,                # PyTensor backend of the compiled bundle
    compile_kwargs: dict | None = None,
    **deprecated,                              # superseded arguments, such as step, init and initvals:
                                               # translated with a FutureWarning; any other name raises TypeError
) -> DataTree:                                 # storage.result()
    return start_sampling(...same arguments...).result()     # blocks; re-raises errors; Ctrl+C → stop()


def start_sampling(...same arguments...) -> RunHandle:          # the non-blocking alternative
    return setup_sampling(...same arguments...).start()


def setup_sampling(...same arguments...) -> PreparedRun:        # setup only; see "Setting up and starting separately"
    ...


async def sample_async(...same arguments...) -> DataTree:
    return await start_sampling(...same arguments...).wait_async()
```

- **`sample` is exactly `start_sampling(...).result()`.** There is one implementation, so the blocking and non-blocking paths can't drift apart.
- **`draws` and `tune` only feed the default schedule, `default_schedule(step, tune, draws)`.** `tune=None` resolves to the step's `default_tune`. A compound step takes the largest of its blocks', as `get_default_tune_steps` does today (`pymc/sampling/mcmc.py:128`).
- **`sampler=None` is `StepSampler()`:** `assign_steps` chooses the steps, and each step's default initialization and schedule apply, as today. Everything that configures the algorithm is a setting of its sampler (see [Configuring the algorithm](#configuring-the-algorithm-sampler)).
- **Settings that only feed the default schedule can't be combined with an explicit one.** Passing `draws` or `tune` together with a sampler that has an explicit `schedule` is an error. So is a schedule together with a step that sets an adaptation setting, such as `StepSampler(step=pm.NUTS(target_accept=0.9), schedule=...)` (see [Steps](#the-contract)). They are never silently ignored.
- **`backend` and `compile_kwargs` become compile options once**, through `resolve_backend_compile_kwargs` (`pymc/pytensorf.py:918`) as today, and go to `Bundle.build`. The translation folds `backend` into `compile_kwargs["mode"]`, and raises when both are given, as today. `backend` also stays in the request as the user passed it, so a sampler can list it in `accepts`, and an external sampler that compiles the model itself can read it, declare which backends it accepts, and raise for any other.
- **`cores` stays.** It is the most chains that run at once. When PyMC's sampler has no runner, `cores` chooses one as today: `ProcessRunner` when `cores > 1` and `chains > 1`, otherwise `InlineRunner` (see [PyMC's samplers and runners in v1](#pymcs-samplers-and-runners-in-v1)). A library's sampler must accept it, or it raises.
- **`progressbar` is kept as a shorthand** for the default monitors, because nearly every call uses it. Whether it stays permanently is an open question.

### Configuring the algorithm: `sampler=`

`sampler=` takes the algorithm, with every setting that belongs to it. `pymc.sample` keeps the settings that every algorithm shares.

| Sampler | Its settings | Example |
|---|---|---|
| `StepSampler`: MCMC with PyMC's steps, and the default | the step, the initialization, with its initial values, the adaptation schedule, and the runner | `StepSampler(step=pm.NUTS(target_accept=0.9), init=SupportPoint(jitter=True) >> ADVI())` |
| `SMCSampler` | the mutation kernel, the threshold, the most stages, the starting populations, and the runner | `SMCSampler(kernel=MH(), threshold=0.6)` |
| a library's sampler | the library's own, named as the library names them | `NutpieSampler(low_rank_mass_matrix=True)`, or `"nutpie"` for its defaults |

```python
# Today's defaults: assign_steps chooses the steps; each step's default initialization and schedule
dt = pm.sample(1000, tune=1000, chains=4)              # sampler=None → StepSampler()

# A step with its own settings
dt = pm.sample(1000, sampler=pm.StepSampler(step=pm.NUTS(target_accept=0.9)))

# An initialization pipeline: the support point with initial values, jittered, then ADVI
dt = pm.sample(
    1000,
    sampler=pm.StepSampler(
        init=SupportPoint(initvals={"sigma": 1.0}, jitter=True) >> ADVI(n=50_000),
    ),
)

# A compound step, with an adaptation schedule of its own (see "Phases and schedules")
dt = pm.sample(sampler=pm.StepSampler(step=CompoundStep((nuts, mh)), schedule=schedule))

# Where the chains run: chosen from cores and chains, as today, unless a runner is given
dt = pm.sample(1000, chains=8, sampler=pm.StepSampler(runner=ProcessRunner(cores=4, mp_ctx="spawn")))

# SMC takes the same form
dt = pm.sample(2000, chains=4, sampler=pm.SMCSampler(kernel=IMH(), threshold=0.5))

# A library's sampler: import it from the library, or look its class up by name
from nutpie.pymc_adapter import NutpieSampler      # wherever nutpie puts it; or
NutpieSampler = pm.get_sampler("nutpie")           # the class nutpie's entry point names
dt = pm.sample(1000, sampler=NutpieSampler(low_rank_mass_matrix=True))

# By name, with its default settings: "pymc", "smc", or an installed library's sampler
dt = pm.sample(1000, sampler="nutpie")
dt = pm.sample(2000, sampler="smc")
```

- **A sampler is an immutable configuration.** Building one compiles nothing. Its `setup` does that, with the model, when the run is set up (see [Setting up and starting separately](#setting-up-and-starting-separately)).
- **A name stands for a sampler with its default settings.** `"pymc"` is `StepSampler()`, `"smc"` is `SMCSampler()`, and a library's name, such as `"nutpie"`, is its sampler built without arguments, found through its entry point (see [Entry points](#entry-points-plugging-in-without-changing-pymc)). `pm.list_samplers()` lists the names.
- **To change a setting, users build the sampler.** They import its class from the library that provides it, or get the class by name with `pm.get_sampler("nutpie")`, under the same security rules as `sampler="nutpie"`. So they don't need to know which module it is in. There is no argument for a named sampler's settings, as `nuts_sampler_kwargs` is today: a dict of settings is what `sampler=` replaces, because nothing checks it until the library reads it. A constructor checks its settings, so a misspelled one raises a `TypeError` at once.
- **Initial values are a setting of the initialization's root**, `SupportPoint(initvals=...)`, so `init` is the one setting for where the chains start. A pipeline without a root gets `SupportPoint()`, without initial values, put in front. To keep a step's default initialization and add initial values, users write its root with them: for NUTS, `SupportPoint(initvals=..., jitter=True)`. `step.default_init()` shows what the default is.
- **`draws` and `tune` stay `pymc.sample`'s**, because every MCMC algorithm takes them, PyMC's and the libraries'. They feed the default schedule, so passing them together with an explicit `schedule` raises: the schedule sets the length of every phase.
- **`cores` stays too.** Without a runner, it chooses where `StepSampler` and `SMCSampler` run their chains, as today: in worker processes when `cores > 1` and `chains > 1`, otherwise in the calling thread. A library's sampler that runs chains in parallel takes it as well.
- **A setting the chosen algorithm can't use can't be passed.** `SMCSampler` has no `schedule` setting, and nutpie's sampler has no `step`. `pymc.sample(tune=500, sampler=SMCSampler())` raises, because SMC doesn't tune (see [The sampler contract](#the-sampler-contract)).
- **The deprecated forms keep working for a while.** `pymc.sample(step=..., init=..., initvals=...)` builds `StepSampler(step=..., init=...)` with a `FutureWarning`, with the initial values on the root of the initialization that the call would have used. Passing them together with `sampler=` raises (see [What happens to each existing argument](#what-happens-to-each-existing-argument)).
- **SMC no longer needs an entry point of its own.** `sample_smc` becomes a wrapper around `pymc.sample(sampler=SMCSampler(...))` (see [SMC](#smc)).
- **The public names are open.** `StepSampler`, `SMCSampler`, `InlineRunner`, `ProcessRunner` and `get_sampler` are names in the code. Shorter ones for users, such as `pm.MCMC(...)`, `pm.SMC(...)` or the meeting notes' `pm.nuts(target_accept=0.9)`, are an open question (see [Open questions](#open-questions)).

### What happens to each existing argument

| Existing argument | Status | Becomes |
|---|---|---|
| `draws`, `tune` | kept | the default schedule, `default_schedule(step, tune, draws)`; a library's sampler takes them too |
| `chains`, `random_seed`, `model`, `backend`, `compile_kwargs` | kept | settings shared by every step and sampler |
| `sampler` | new | the algorithm, with all its settings: `StepSampler(...)`, the default; `SMCSampler(...)`; a library's sampler, as an instance or by name |
| `step` | deprecated | the sampler's: `StepSampler(step=...)`; legacy `BlockedStep`s are wrapped in `LegacyStep` |
| `initvals` | deprecated | the root of the sampler's initialization: `StepSampler(init=SupportPoint(initvals=...))`. They go on the root of the initialization that the call would have used, the `init` string's or the step's default, so the starting points are today's. With `nuts_sampler=`, on the root of the library sampler's `init` |
| `cores` | kept | the most chains run at once. When PyMC's sampler has no runner, it chooses one as today: `ProcessRunner` when `cores > 1` and `chains > 1`, otherwise `InlineRunner`. A library's sampler must accept it, or it raises |
| `progressbar` | kept, as a shorthand | shapes the default monitors: `False` leaves out the progress bar or file, and a string such as `"combined"` configures the bar (see [Monitors](#monitors)) |
| `init` | deprecated | the sampler's: `StepSampler(init=...)`, an `InitStrategy` or a pipeline of them; a string becomes an initialization plus NUTS's `mass_matrix_adapter` (table below) |
| `**kwargs` for steps (`target_accept`, `nuts={...}`) | deprecated | the step's constructor: `StepSampler(step=pm.NUTS(target_accept=0.9))` |
| `n_init`, `jitter_max_retries` | deprecated | the init stages' arguments: `ADVI(n=...)`, `SupportPoint(jitter=True, max_retries=...)` |
| `nuts_sampler`, `nuts_sampler_kwargs` | deprecated | `sampler="nutpie"`, or another library's name; the adapter turns `nuts_sampler_kwargs` into its sampler's arguments (`NutpieSampler(...)`, `BlackjaxSampler(...)`) |
| `mp_ctx`, `blas_cores` | deprecated | the runner's: `StepSampler(runner=ProcessRunner(mp_ctx=..., blas_cores=...))` |
| `progressbar_theme`, `quiet`, `callback` | deprecated | monitors: `ProgressBarMonitor(theme=...)`; `quiet=True` leaves out `LogMonitor`; `CallbackMonitor(fn)` |
| `compute_convergence_checks` | deprecated | whether the run report includes convergence checks (`RunReport.convergence`) |
| `trace`, `var_names`, `discard_tuned_samples`, `keep_warning_stat`, `idata_kwargs` | deprecated | the storage, over the backend passed as `trace=`: `ZarrStorage(...)` over a `ZarrTrace`, `TraceStorage(backend)` over an mcbackend `Backend`, and otherwise `MemoryStorage(var_names=..., ...)`, over `NDArray` |
| `return_inferencedata` | deprecated, then removed; `MultiTrace` is no longer returned, but stays inside the storages | — |

The translation has a few known pitfalls, each of which gets its own test: array-like `random_seed` values, `tune=None` resolving to each step's default, and forwarding `backend` to external samplers.

`schedule=` was never released, so it is only a setting of the sampler, `StepSampler(schedule=...)`, with no deprecated form.

**`initvals` without `init` needs the step**, because the initial values go on the root of the step's default initialization. So when no step was passed either, the translation asks `StepSampler.default_step(model)` for it, as setup would, and passes it to the sampler as `step=`.

Our implementation plan's second internal milestone, [M2](#concrete-plan-and-internal-milestones), ports NUTS and HMC as stateless steps, moves their adaptation out of `QuadPotential*` into adapters such as `DualAveraging` and `WindowedDiag`, and adds the initialization strategies. It is optional. With it, each deprecated `init` string becomes an initialization and a value for NUTS's `mass_matrix_adapter` adaptation setting, as in the table below. NUTS's default schedule always also has `DualAveraging` for the step size. The adapters are shown without their bindings, which come from the presets in `hmc` (see [Adapters](#adapters)). Without M2, the strings keep going through today's `init_nuts` until they are removed.

| `init=` today | Initialization | NUTS's `mass_matrix_adapter` |
|---|---|---|
| `"adapt_diag"` | `SupportPoint()` | `WindowedDiag()` (today's foreground/background window scheme) |
| `"jitter+adapt_diag"` (`"auto"`) | `SupportPoint(jitter=True)` | `WindowedDiag()` |
| `"jitter+adapt_diag_grad"` | `SupportPoint(jitter=True)` | `WindowedDiagGrad()` (today's `QuadPotentialDiagAdaptExp`) |
| `"advi+adapt_diag"` | `SupportPoint() >> ADVI(n=200_000)` | `WindowedDiag(from_approx=True)`, seeded from the ADVI approximation |
| `"advi"`, `"advi_map"` | `SupportPoint() >> ADVI()`, `SupportPoint() >> MAP() >> ADVI()` | `False`: a fixed diagonal inverse mass matrix from the initialization result |
| `"map"`, `"jitter+map"` | `SupportPoint() >> MAP()`, `SupportPoint(jitter=True) >> MAP()` | `False`: a fixed dense one, the inverse of the Hessian at the MAP |
| `"adapt_full"`, `"jitter+adapt_full"` | `SupportPoint()`, `SupportPoint(jitter=True)` | `WindowedFull()` |

These reproduce today's starting points, with one deliberate difference. Today's ADVI-based inits ignore `initvals`: `pm.fit` starts from the model's default initial point (`pymc/variational/opvi.py:777`), and the starting points computed before it are discarded. In the new pipelines ADVI starts from the root, so it uses the root's initial values when they are given.

### Setting up and starting separately

A run has two stages: setup compiles the model and initializes the chains, and start runs them. `start_sampling` does both, but a user can also do them one at a time, and look at what setup built before anything runs. This matters most for samplers whose setup builds something worth inspecting. For example, nutpie's developers want users to inspect its compiled model, plot it, and change it, before the run starts.

```python
def setup_sampling(...same arguments as start_sampling...) -> PreparedRun: ...


@dataclass(frozen=True)
class PreparedRun(Generic[SpecT]):
    sampler: Sampler[SpecT, Any]                 # with its runner chosen
    spec: SpecT                                  # what setup built: the bundle, the starting points, ...
    storage: Storage                             # storage=, else the default
    monitor: Monitor                             # monitor=, else the defaults that progressbar shapes
    resumed: bool = False                        # the storage already holds this run

    def replace(self, **changes) -> "PreparedRun[SpecT]": ...
    def start(self) -> RunHandle: ...            # storage.begin, then sampler.start
```

```python
prepared = pm.setup_sampling(1000, chains=4, sampler=NutpieSampler())   # compiles and initializes; nothing runs

prepared.spec.init_result.positions          # each chain's starting point
prepared.spec.compiled                       # nutpie's compiled model, to inspect or plot

# Change what setup built, through the methods the sampler's spec offers
prepared = prepared.replace(spec=prepared.spec.with_transform_adapt(...))

handle = prepared.start()                    # storage.begin, then sampler.start
dt = handle.result()
```

- **`start_sampling(...)` is `setup_sampling(...).start()`**, and `pymc.sample` is `start_sampling(...).result()`. So there is one implementation, and the three can't drift apart.
- **Setup does everything slow:** validation, compilation, initialization, ADVI or Pathfinder included, and the starting states. So `start` returns at once.
- **Storage begins at `start`, not at setup.** So the spec that storage records is the one that runs, after any change, and a prepared run that is never started leaves nothing in storage.
- **PyMC doesn't validate a changed spec again.** The spec is the sampler's. A sampler whose spec users may change offers methods that keep it valid, as nutpie's `with_*` methods do for its compiled model. Replacing a field by hand isn't checked.
- **A prepared run starts once.** A second `start` raises, because its storage already holds the run. Another run needs another `setup_sampling`.
- **On a storage that already holds a run**, `setup_sampling` resumes it, as `start_sampling` does: the spec is rebuilt from the run's record and checkpoints, and `start` doesn't call `begin`.
- **The names `setup_sampling` and `PreparedRun` are open**, with the others in [Open questions](#open-questions).

### Blocking, non-blocking and resuming

```python
# As today: blocks until done and returns a DataTree
dt = pm.sample(1000, tune=1000, chains=4, sampler=pm.StepSampler(step=pm.NUTS(target_accept=0.9)))

# The non-blocking alternative: same arguments, returns immediately
handle = pm.start_sampling(1000, chains=4, storage=ZarrStorage("run.zarr", checkpoint_every=100))
handle.progress()        # per chain: iteration, phase, selected stats
handle.pause(); handle.resume()
handle.stop()            # graceful: stops at a consistent point, keeps draws, saves states
dt = handle.result()  # blocks; re-raises worker errors

# From a coroutine, e.g. in a Jupyter cell or a web server
dt = await pm.sample_async(1000, chains=4)

# Later, possibly in a new Python process, even after a crash: continue from the last checkpoint
dt = pm.sample(storage=ZarrStorage("run.zarr"))

# The returned DataTree carries the sampler state too, so a stopped run continues from its result,
# also after it was saved to disk and loaded again
dt = pm.sample(storage=MemoryStorage.from_datatree(dt))

# A finished run that needs more draws: every chain continues from its end
dt = pm.extend(ZarrStorage("run.zarr"), draws=1000)
```

### Extending a finished run

A finished run can go on with more draws, for example when its ESS turns out too low. `extend` reopens the run, appends phases to its schedule, and continues every chain from where it ended:

```python
def start_extending(
    storage: Storage,
    draws: int | None = None,                    # one sampling phase of this many draws...
    *,
    schedule: Schedule | None = None,            # ...or these phases; exactly one of the two
    model: Model | None = None,
    sampler: Sampler | None = None,              # a configured instance of the recorded sampler
    monitor: Monitor | Sequence[Monitor] | None = None,
    progressbar: bool | ProgressBarOptions = True,
) -> RunHandle:
    model = modelcontext(model)
    stored = storage.reopen()                    # a finished run only; takes the lock
    sampler = resolve_sampler(sampler or stored.run.sampler_name)   # an instance must have the recorded name
    checkpoint = stored.decode(sampler.checkpoint_codec)
    spec = sampler.resume(model, checkpoint)     # rebuilds the bundle; checks its fingerprint
    sampler = sampler.for_run(None, spec.chains) # the instance's runner, else one chosen as today
    phases = schedule if schedule is not None else [
        Phase(next_extension_name(spec.schedule), (), Iterations(draws), warmup=False)   # "extend-1", "extend-2", ...
    ]
    spec = sampler.extend(spec, phases)          # checks the phases and appends them
    storage.extend(spec, run_record(sampler, spec))
    monitor = monitor if monitor is not None else default_monitors(progressbar, storage)
    return sampler.start(spec, storage, monitor)


def extend(...same arguments...) -> DataTree:
    return start_extending(...same arguments...).result()
```

- **The step, the initialization and the seeds come from the run record**, so `extend` takes none of them. `sampler=` lets the user pass a configured instance of the sampler the run recorded, such as `StepSampler(runner=ProcessRunner(cores=8))`, to run it elsewhere. It raises if the instance sets a setting of the algorithm, such as a step, because the run record holds those.
- **The appended phases are sampling phases.** In v1, every appended phase has `warmup=False`, so the posterior stays contiguous. They pass the same checks as any schedule, with the run's `InitResult` for an adapter that needs an approximation (see [Validation](#validation)). Their names must be new.
- **Every chain continues from its end.**
  - An `"end"` checkpoint means the chain is done only at the schedule's last phase. Once phases are appended, it reads as the end of its phase, so `run_chain` goes on with the first appended phase.
  - Every sampler's `resume` applies this rule. So a crash during an extended run resumes as usual, because `resume` reads the extended schedule from the run record.
- **The draws are the ones a longer run would have produced.** Each chain's RNG is in its state, and its end checkpoint holds the state its last phase ended with. So extending a run by 1,000 draws gives the same draws as a run whose schedule had the extra phase from the start.
- **Which runs can be extended:**
  - Every chain ended its schedule, so the status is `"finished"`. A stopped run is resumed instead (see [Blocking, non-blocking and resuming](#blocking-non-blocking-and-resuming)).
  - The sampler implements `extend`, and so `resume` and a `checkpoint_codec`. PyMC's step samplers do; `SMCSampler` doesn't (see [SMC](#smc)).
  - The step is `extendable`. A chain's end checkpoint holds `step.finalize(state)`, which is the state itself for most steps. A step whose `finalize` changes the state sets `extendable = False`. A chain whose step `is_finished` also can't go on.
- **Storage grows between runs, never during one.** `reopen` takes the lock and raises unless the run is finished. `extend` rewrites the run record with the extended schedule, grows each chain's arrays by the appended phases' bounds, and marks the run `"running"`. Both run in the calling process before any chain starts. The appended draws continue the `draw` dimension.
- **The report is replaced at the end.** `finalize` stores a new `RunReport`: its draws per phase include the appended phases, its sampling time adds up both runs, and its convergence checks cover every draw.

## The run handle

`Sampler.start` returns a `RunHandle` at once. A sampler with worker processes, threads or a device of its own runs in the background from then on. One that runs its chains in the calling thread, such as `StepSampler` on `InlineRunner`, runs while `result()` or `wait_async()` drives it (see [How `InlineRunner` runs](#pymcs-samplers-and-runners-in-v1)). The handle is the user's view of the run: its status, its progress, the controls, and its result. `pymc.sample` is `start_sampling(...).result()`, so most users never see the handle.

```python
RunStatus = Literal["pending", "running", "paused", "stopping",
                    "finished", "stopped", "cancelled", "failed"]


class RunHandle(ABC):                    # each sampler, or PyMC's helper for external runs, subclasses it
    @property
    @abstractmethod
    def status(self) -> RunStatus: ...
    @property
    @abstractmethod
    def capabilities(self) -> SamplerCapabilities: ...

    # Controls; by default each raises UnsupportedControl. A handle overrides those its
    # sampler's capabilities.controls lists
    def pause(self) -> None: ...
    def resume(self) -> None: ...
    def stop(self) -> None: ...          # checkpoints every chain, then ends the run: resumable
    def cancel(self) -> None: ...        # ends the run at once; a resume starts from the last checkpoint
    def checkpoint(self, timeout: float | None = None) -> None: ...   # returns once every chain saved one

    # Watching the run
    def progress(self) -> Mapping[int, ProgressEvent]: ...   # each chain's latest
    def add_done_callback(self, fn: Callable[["RunHandle"], None]) -> None: ...

    # The result
    def result(self, timeout: float | None = None) -> DataTree: ...   # waits until the run is done
    async def wait_async(self) -> DataTree: ...                         # the same, for asyncio code

    # Scoping the run to a with block
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc) -> None: ...   # ends a run still going and waits for it; never raises over exc
```

**The status.**

- `"pending"`: `start` has returned, and the chains haven't started yet, for example while worker processes start, or, for an inline run, until `result()` or `wait_async()` drives it.
- `"running"` and `"paused"`, back and forth through `pause` and `resume`.
- `"stopping"`: `stop` was called, and the chains are saving their checkpoints.
- **The final statuses**, the same as the run report's: `"finished"` when every chain has ended its schedule, `"stopped"`, `"cancelled"`, and `"failed"` when a chain, the sampler or the storage raised.

**A run is done once its status is final.** By then everything has been released: the worker processes have exited, storage is finalized and its lock released, and the monitor has received `on_finish`. Nothing needs closing afterwards. The handle stays usable for reading the status, the progress and the result.

**The controls** act at each chain's next control point (see [Driving the loop](#driving-the-loop)).

- `pause`, `resume`, `stop` and `cancel` return at once, and the status shows when they have taken effect. `result` waits for a stopped or cancelled run to end.
- `checkpoint` returns once every chain has saved its checkpoint, so the caller knows what a resume would recover. It raises `TimeoutError` after `timeout` seconds, and the checkpoints are still saved.
- On a run that is done, the controls do nothing.

**`progress()`** returns each chain's latest `ProgressEvent`, the event monitors receive (see [Monitors](#monitors)): the chain's phase, its iterations in the phase, the time spent in it, and its monitored stats. The sampler keeps these up to date in the calling process, so the call is cheap and doesn't wait for the chains. It is for code that polls instead of registering a monitor, such as a dashboard or a notebook cell. A chain that hasn't started yet is missing from it.

**`add_done_callback(fn)`** calls `fn(handle)` once the run is done: after `storage.finalize` and `monitor.on_finish`, so `fn` can call `handle.result()` without waiting.

- `fn` runs in the thread that ended the run, such as `ProcessRunner`'s controller thread, so it should return quickly.
- On a run that is already done, `fn` is called at once, in the caller's thread, as with `concurrent.futures.Future.add_done_callback`.
- An exception raised by `fn` is logged and ignored.

**`result(timeout=None)`** waits until the run is done and returns the storage's `result()`.

- After `"finished"`, `"stopped"` or `"cancelled"`, it returns the `DataTree` with every draw stored. A stopped run can be resumed from it (see [Blocking, non-blocking and resuming](#blocking-non-blocking-and-resuming)).
- After `"failed"`, it re-raises the error, with the traceback from the worker. The draws stored before the failure stay in storage, and `storage.result()` returns them.
- After `timeout` seconds, it raises `TimeoutError`, and the run goes on.
- **Ctrl+C while it waits calls `stop()`, and a second Ctrl+C calls `cancel()`.** Because `pymc.sample` is `start_sampling(...).result()`, this is how a blocking `pymc.sample` handles Ctrl+C.

**`wait_async()`** is `result()` for asyncio code. `dt = await handle.wait_async()` waits without blocking the event loop, so a Jupyter cell, a web server or a GUI stays responsive during the run.

- The handle holds a `concurrent.futures.Future` that is completed when the run is done. `wait_async` wraps it with `asyncio.wrap_future`, so it can be awaited from any running event loop, Jupyter's included. For an inline run, it awaits the task that drives the run instead (see [How `InlineRunner` runs](#pymcs-samplers-and-runners-in-v1)).
- Cancelling the task that awaits doesn't end the run. `stop` and `cancel` do.
- `sample_async(...)` is `await start_sampling(...).wait_async()`.

**A `with` block bounds the run.** Leaving the block stops a run that is still going, and waits until it has stopped:

```python
with pm.start_sampling(draws=2000, storage=ZarrStorage("run.zarr")) as handle:
    show_dashboard(handle)       # if this raises, the run is stopped and checkpointed
    dt = handle.result()
```

Without it, an exception raised between `start_sampling` and `result` would leave worker processes sampling in the background until the interpreter exits. The block stops the run rather than cancelling it, so the draws are kept and the run can be resumed. Leaving the block after the run is done does nothing.

- **`stop()` and `cancel()` return at once, so `__exit__` waits** until the status is final. When the block exits, the workers have exited and storage is finalized, as after `result()`.
- **A run that can't be stopped is cancelled**, when its sampler supports `cancel` but not `stop`, such as nutpie, which keeps no checkpoints. A run that supports neither is left to finish: `__exit__` warns, and returns without waiting.
- **`__exit__` never hides an exception from the block.** It returns `None`, so the exception propagates. An error while ending the run is logged, and raised only when the block itself raised nothing.

**Threads and Pyodide.**

- The handle is synchronous and thread-safe: any thread can call it.
- **Pyodide** has neither threads nor processes, so its runs are inline.
  - `pymc.sample` still works: `result()` drives the run to the end, without yielding to the browser.
  - `sample_async` drives it as an asyncio task on the browser's event loop, which yields between chunks. So the page or the notebook keeps running, and the controls stay reachable.

## Storage and monitors, from the user's side

Where the draws go and how progress is shown are objects passed to `pymc.sample`, instead of today's `trace`, `idata_kwargs`, `callback` and `progressbar_theme`.

```python
dt = pm.sample(
    1000,
    storage=ZarrStorage("run.zarr", checkpoint_every=100),   # on disk, as it runs; resumable after a crash
    monitor=[ProgressBarMonitor(), CallbackMonitor(fn)],
)
```

- **`storage=`**: `MemoryStorage(var_names=..., ...)`, the default, keeps the run in memory. `ZarrStorage(path, ...)` writes it to disk as it runs. `TraceStorage(backend)` writes it to an mcbackend `Backend`, such as a ClickHouse database. Whichever it is, `pymc.sample` returns the storage's `DataTree`.
- **The storages are built on today's trace backends**, `NDArray`, `ZarrTrace` and mcbackend, so `ZarrTrace` and mcbackend stay supported, and the default result is the one `pymc.sample` returns today. `ZarrStorage` reads stores written by today's `pm.sample(trace=ZarrTrace(...))`.
- **Every storage keeps each chain's latest checkpoint**, with the run's record, so a run whose sampler saves checkpoints, as PyMC's do, can be resumed: from the zarr store after a crash, or from a returned `DataTree` after a stop (see [Blocking, non-blocking and resuming](#blocking-non-blocking-and-resuming)). Passing a storage that holds an unfinished run resumes it.
- **`monitor=`** takes one monitor or several: a progress bar, log lines, a progress file, or `CallbackMonitor(fn)` in place of `callback=`. Without it, `progressbar` chooses the defaults: a progress bar in a terminal or a notebook, and a progress file in a non-interactive session, such as a batch job, where nobody sees a bar.
- **Stopping early is a stop condition of the schedule**, such as `Iterations(5000) | EssAtLeast(400)`, not a monitor's job (see [Stop conditions](#stop-conditions)).

The contracts are in [Storage](#storage) and [Monitors](#monitors).

# Part II: Writing a step or a sampler

This part is for authors of sampling libraries who want PyMC to run their algorithms, such as nutpie, numpyro, blackjax and pymc-bart. It describes the contracts they implement, how PyMC finds their code, and how they test it. M0 defines the contracts, M5 adds the plugin registry and the first adapters, and M8 writes the guide and ports pymc-bart.

The components that PyMC's own steps and samplers are built from are in [Part III](#part-iii-inside-pymc). A step's author reads [Steps](#steps), [Step state](#step-state) and [Compiled bundles](#compiled-bundles) there too.

## A step or a sampler

| A library provides | When | PyMC provides the rest | Examples |
|---|---|---|---|
| a `Step` | its algorithm is one transition, which can run in PyMC's loop | the loop, initialization, adaptation, checkpoints, runners, storage and monitors | pymc-bart's tree sampler; later, blackjax's kernels |
| a `Sampler` | it runs its own loop, warmup included | what it doesn't bring itself: compilation and initialization (`prepare`), storage and monitors (`ChainRecorder`), and a helper for its `RunHandle` | nutpie, numpyro, blackjax |

**A `Step`**, in short. The whole contract is in [The contract](#the-contract).

```python
class Step(ABC, Generic[StateT, BundleT, ParamsT, SignalsT]):
    State: type[StateT]          # everything that changes between transitions, RNG included
    Bundle: type[BundleT]        # the compiled functions it needs, usually one of PyMC's bundles
    Params: type[ParamsT]        # what adapters may tune
    Signals: type[SignalsT]      # what each transition reports to adapters

    def init(self, state: StateT, bundle: BundleT) -> StateT: ...
    def transition(self, state: StateT, bundle: BundleT) -> tuple[StateT, Stats, SignalsT]: ...
```

- **A step is configuration plus a pure transition.** Users pass it to PyMC's sampler: `StepSampler(step=MyStep(...))`.
- **Its state is explicit, and recorded field by field**, so PyMC checkpoints and resumes it without knowing what it holds.
- **It declares the space it works in and the stats it returns**, so PyMC rejects a model or a schedule it can't serve before sampling starts.

**A `Sampler`** implements `setup`, which prepares a run and returns a `RunSpec`, and `start`, which runs it and returns a `RunHandle`. Its constructor takes every setting of its algorithm, named as its library names them, because users pass it, configured, as `sampler=`. Checkpoints are encouraged, not required: a sampler that saves none still runs, but its runs can't be resumed or extended. The contract follows.

## Samplers

This is by far the most important design piece of the document. Every component in [Part III](#part-iii-inside-pymc) was designed with the `Sampler` in mind. They split parts of the MCMC algorithm away from the sampling loop itself: `Step`s handle Markov transitions, `Schedule`s handle tuning, `Storage` and `Monitor`s handle the output. What remains, and is the `Sampler`'s responsibility, is the loop that builds the chain of draws, and the setup that prepares it.

### What a sampler does

A sampler handles a run in two steps:

- **`setup(model, request)` prepares the run in the calling process**, and returns a `RunSpec`. It validates the arguments, compiles what the run needs and initializes the chains, all before any chain starts.
- **`start(spec, storage, monitor)` runs it**, and returns a `RunHandle` at once.

`Sampler` is one contract for every sampler, PyMC's and external libraries'. There are two kinds:

- **PyMC's `StepSampler` runs PyMC `Step`s in the canonical loop**, `run_chain`. Its settings are the algorithm's: the step, the initialization and the schedule. Where and when its chains run is its runner's business: `InlineRunner` in the calling thread, `ProcessRunner` in worker processes, and possibly future runners on a Dask cluster. A step sampler that compiles its loop, for example in JAX, would subclass `StepSampler` and reuse its `setup`.
- **Other samplers run a whole loop of their own**: PyMC's `SMCSampler`, or a library's, such as nutpie's in Rust. They need no `Step`: the algorithm's settings are the sampler's own, and so is any warmup. Each defines its own `RunSpec` subclass, holding whatever its loop needs, such as nutpie's compiled model.

Both kinds build on the same parts, so their output looks the same, and the settings they share mean the same thing with each:

- `prepare` compiles the bundle and initializes the chains (see [Body](#body)).
- Each chain's `ChainRecorder` carries its draws to storage and its events to the monitor (see [The canonical loop](#the-canonical-loop)).

Every spec extends one base class, and storage, monitors and the run handle read only its fields:

```python
@dataclass(frozen=True, kw_only=True)
class RunSpec:                                   # what every sampler's setup returns
    description: str                             # for log lines and the output's attributes, e.g. "NUTS: [mu, sigma]"
    bundle: CompiledBundle                       # postprocesses every chain's draws
    init_result: InitResult                      # positions and approximation from initialization
    schedule: ResolvedSchedule                   # the phases (see "The canonical loop"); adapters only for step samplers
    stats: Mapping[str, Stat]                    # every stat the draws carry
    seeds: tuple[int, ...]                       # one per chain, from prepare
    checkpoint: Checkpoint[Any] | None = None    # set when resuming

    @property
    def chains(self) -> int:
        return len(self.seeds)


@dataclass(frozen=True, kw_only=True)
class StepRunSpec(RunSpec):                      # what StepSampler.setup returns
    step: Step
    states: Mapping[tuple[int, ...], StepState]  # the chains a state holds → its starting state:
                                                 # (ch,) for a chain step, a group's chains for a population step;
                                                 # until M6, keyed by chain: Mapping[int, StepState]
    checkpoint: Checkpoint[ControlPoint] | None = None   # narrowed: StepCheckpointCodec decodes it
```

- **A step sampler sends its spec to its workers, so a `StepRunSpec` must pickle whole.** Pickle is only used between the calling process and its own workers, never in what storage keeps.
- **Storage records the spec as the sampler encodes it** (`Sampler.record`; see [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)).
  - By default, `record` encodes the base fields, with the bundle's fingerprint in place of the bundle. A sampler that resumes adds its own fields. `StepSampler` records the description, the step, the schedule, the seeds, the initialization result and each chain's starting state, and takes the stats from the step again on resume.
  - The sampler's `resume` rebuilds the spec from that record, with a fresh bundle whose fingerprint must match.
  - A field that isn't recorded, such as nutpie's compiled model, is rebuilt by `resume`, or its sampler doesn't resume.

For a step sampler, running the chains is split into two areas of influence:

- **How a chain is supposed to run:** PyMC prescribes what we call the canonical loop, `run_chain`: complete the step's state, run adapters, detect some phase stop conditions, fix the tuned values, and save a checkpoint at every phase end and at the chain's end.
- **Where and when chains run:** the sampler's runner is responsible for this. It runs the chains in the calling thread or in worker processes, drives each chain's generator, and implements the controls: pause, stop, cancel and checkpoint. The sampler gives each chain its recorder. A step sampler that compiles its loop is its own runner.

So the step decides how a chain moves, the schedule how it is tuned, and the runner where and when it runs.

`run_chain` has two roles:

- **It is the code that `StepSampler` runs on every runner:** `InlineRunner` and `ProcessRunner`, and potentially future runners that change where the chains run, for example using Dask for distributed computation. A future step sampler that compiles the loop, for example in JAX, follows the same rules, with chunk boundaries as its control points (see [Lowering the loop](#lowering-the-loop-to-an-accelerated-language-future)).
- **It is the reference for a sampler that runs its own loop**, such as nutpie's. That sampler never calls `run_chain`, but it produces the same events in the same order (see [What every run produces](#what-every-run-produces)), through the same `ChainRecorder`s.

### The sampler contract

```python
SpecT = TypeVar("SpecT", bound=RunSpec)
CkptT = TypeVar("CkptT", bound=ChainCheckpoint)  # what one chain's checkpoint holds


class Sampler(ABC, Generic[SpecT, CkptT]):
    name: ClassVar[str]                          # its name in the plugin registry and in checkpoints
    accepts: ClassVar[frozenset[str]]            # the arguments of pymc.sample it uses; the others raise
    checkpoint_codec: CheckpointCodec[CkptT] | None = None   # how its checkpoints are stored; None: it saves
                                                 # none. Not a ClassVar, which can't hold a type variable

    def __init__(self, **config): ...            # typed, immutable settings: all of the algorithm's

    def __init_subclass__(cls, **kwargs): ...    # raises for a name in accepts that isn't a SampleRequest
                                                 # field, and for a resume without a checkpoint_codec

    @property
    def capabilities(self) -> SamplerCapabilities: ...   # a class attribute is enough for most samplers;
                                                         # PyMC's take their runner's

    # In the calling process, before any chain starts
    def for_run(self, cores: int | None, chains: int) -> Self:   # before setup or resume
        return self                              # PyMC's samplers choose their runner here, if none was given

    @abstractmethod
    def setup(self, model: Model, request: SampleRequest) -> SpecT: ...

    def record(self, spec: SpecT) -> Encoded:    # what storage.begin stores for a resume
        return encode_run_spec(spec)             # the base fields; a sampler that resumes adds its own

    def resume(self, model: Model, checkpoint: Checkpoint[CkptT]) -> SpecT:   # from what storage holds
        raise UnsupportedControl("resume", sampler=self.name)

    def extend(self, spec: SpecT, phases: Schedule) -> SpecT:   # a resumed, finished run, with phases appended
        raise UnsupportedControl("extend", sampler=self.name)

    @abstractmethod
    def start(self, spec: SpecT, storage: Storage, monitor: Monitor) -> RunHandle: ...

    def default_chains(self, cores: int | None) -> int:          # cores=, if the user passed it
        return max(2, cores or min(4, os.cpu_count() or 1))     # as today: max(2, cores), cores = min(4, CPUs)


class StepSampler(Sampler[StepRunSpec, ControlPoint]):   # PyMC's MCMC: runs Steps in the canonical loop
    name = "pymc"
    checkpoint_codec = StepCheckpointCodec()     # "pymc/1": arrays and JSON, field by field; no pickle

    def __init__(
        self,
        step: Step | BlockedStep | Sequence[Step | BlockedStep] | None = None,  # legacy steps run via LegacyStep
        *,
        init: InitStrategy | None = None,        # a stage or a pipeline, its root with the initial values;
                                                 # None → step.default_init()
        schedule: Schedule | None = None,        # None → default_schedule(step, tune, draws)
        runner: Runner | None = None,            # None → for_run chooses one from cores and chains
    ): ...

    def for_run(self, cores, chains) -> "StepSampler": ...     # the runner, if None: default_runner(cores, chains)
    def setup(self, model, request) -> StepRunSpec: ...        # see "Body"
    def record(self, spec) -> Encoded: ...       # adds the step and each chain's starting state
    def resume(self, model, checkpoint) -> StepRunSpec: ...    # rebuilds the bundle; checks its fingerprint
    def extend(self, spec, phases) -> StepRunSpec: ...         # checks, resolves and appends the phases

    # Optional hooks
    def default_step(self, model: Model) -> Step:              # when the user passes no step
        return assign_steps(model)                             # competence, as today

    def check_step(self, step: Step) -> None:                  # raises for a step it can't run
        return None


@dataclass(frozen=True, kw_only=True)
class SampleRequest:                             # pymc.sample's arguments after translation; nothing resolved
    draws: int
    tune: int | None
    chains: int | None                           # chains=, else sampler.default_chains(cores); set before setup
    cores: int | None                            # chooses PyMC's runner, or goes to a library's sampler
    random_seed: RandomState
    model_transform: Callable[[Model], Model] | None
    backend: str | None                          # as passed, for accepts and for samplers that compile
                                                 # the model themselves
    compile_kwargs: dict                         # backend= already folded in
    sampler: Sampler | str | None                # the algorithm's settings are in here; never in the request
    storage: Storage | None
    monitor: Monitor | Sequence[Monitor] | None
    progressbar: bool | ProgressBarOptions
    given: frozenset[str]                        # the arguments the user passed


@dataclass(frozen=True)
class SamplerCapabilities:
    controls: frozenset[Literal["pause", "resume", "stop", "cancel", "checkpoint"]]
    progress: Literal["per_draw", "per_chunk", "end_only"]
    streaming_output: bool        # draws arrive during the run, or only at the end
    live_stats: bool              # the draws' stats reach the monitor during the run


@dataclass(frozen=True, kw_only=True)
class ChainCheckpoint:                           # every sampler's checkpoint extends it; PyMC reads only these
    progress: PhaseProgress                      # where the chain is in the schedule
    boundary: Literal["phase_end", "end"] | None = None   # set at a phase end and at the chain's end


@dataclass(frozen=True, kw_only=True)
class OpaqueCheckpoint(ChainCheckpoint):         # for a library with its own binary format
    data: bytes                                  # PyMC stores it as one uint8 array and never reads it


class CheckpointCodec(Protocol[CkptT]):
    format: str                                  # family and version, e.g. "pymc/1", "nutpie/1"
    def encode(self, payload: CkptT) -> Encoded: ...
    def decode(self, encoded: Encoded, format: str) -> CkptT: ...   # raises for a version it can't read
```

- **Every checkpoint extends `ChainCheckpoint`.** So whatever else a sampler saves, PyMC knows where each chain was, for every sampler and without its codec:
  - The recorder builds the stored header from these fields, and checks them against the draws it has received.
  - `start_sampling` reads them on resume, for example to tell the monitor where each chain starts (`RunInfo.start`).
- **A step sampler's checkpoint is its `ControlPoint`** (see [The canonical loop](#the-canonical-loop)), which adds the step state and the adapter states.
- **PyMC ships three codecs:**
  - `StepCheckpointCodec`, for its step samplers;
  - `StructuredCodec(cls, format)`, for a library's own `ChainCheckpoint` subclass, recorded field by field like a step state;
  - `OpaqueCodec(format)`, for an `OpaqueCheckpoint`. Its base fields go into JSON, and its bytes into one `uint8` array.

  A library can also write its own codec. `Encoded`, arrays plus JSON, is what storage writes (see [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)).

- **`setup` and `start` are required.** `checkpoint_codec`, `record`, `resume`, `extend`, `default_chains`, `for_run` and `StepSampler`'s hooks are optional. A sampler without `resume` produces runs that can be restarted but not resumed, and a sampler without `extend` produces runs that can't be extended (see [Extending a finished run](#extending-a-finished-run)).
  - An optional operation that a sampler, a run handle or a storage doesn't support raises `UnsupportedControl`, from `pymc.exceptions`. It is a `NotImplementedError` that names the operation and who doesn't support it, such as `'resume' is not supported by 'nutpie'`.
- **A sampler doesn't have to checkpoint.** PyMC supports this, though it doesn't encourage it, for example for a library that has no way to save its state yet. Such a sampler has no `checkpoint_codec`, and is declared as `Sampler[MyRunSpec, Never]`:
  - Its capabilities can't list `"stop"` or `"checkpoint"`, which both save checkpoints. So a `with` block cancels its run instead of stopping it. Because `capabilities` can be a property, this is checked when a run is set up, after `for_run`.
  - It can't override `resume`. `Sampler.__init_subclass__` checks this when the class is defined.
  - At its phase ends and its end, its recorders only write the open batch.
  - Its runs can't be resumed, after a stop, a crash or from a returned `DataTree`, and can't be extended. The run record says so, so a storage that holds such a run raises `UnsupportedControl` when asked to resume it, before it drops any draw.
  - If its run fails or is cancelled, the draws already in storage can still be read, with `storage.result()`, but the rest of the run is lost. With `streaming_output=False`, that is all of it.
  - The conformance kit skips the checkpoint checks for it, checks that resuming its run raises, and reports that its runs can't be resumed.
- **There is no separate contract for samplers that run their own loop.** `Sampler` is that contract, and PyMC's MCMC is its first subclass, `StepSampler`. So `start_sampling` never needs to know what a step is: it calls `setup`, then `start` (see [Body](#body)).
- **A sampler holds every setting of its algorithm.** The step, the initialization and the schedule are `StepSampler`'s constructor arguments, the kernel is `SMCSampler`'s, and nutpie's settings are `NutpieSampler`'s. So users configure each algorithm the same way, and a sampler never receives a setting it doesn't define. Only the settings that every algorithm shares come through the request.
- **`setup` does everything slow, and validates first.** It compiles, initializes and builds the starting states, so `start` can return at once. Whatever can be checked without compiling is checked first: `StepSampler.setup` checks the schedule before it compiles anything, so a mistake raises in a second instead of after minutes of compilation or ADVI.
- **Every `setup` should call `prepare`, as PyMC's do.** It is the shared middle: the bundle cache with `model_transform` and the backend, the space check, initialization and the seeds. So these settings mean the same thing with every sampler. The conformance kit checks that a sampler honours the ones it accepts (see [Conformance kit](#conformance-kit)).
- **`accepts` lists the arguments of `pymc.sample` that the sampler uses**, out of those every algorithm may share: `draws`, `tune`, `chains`, `cores`, `random_seed`, `model_transform`, `backend` and `compile_kwargs`. `start_sampling` raises for any other argument the user passed, before `setup`, so nothing is silently ignored. `model`, `sampler`, `storage`, `monitor` and `progressbar` are `start_sampling`'s own, so every sampler accepts them.
  - `Sampler.__init_subclass__` checks that every name in `accepts` is a field of `SampleRequest`, so a misspelt name raises when the class is defined.
  - `backend` is a field of its own, as the user passed it, and is also folded into `compile_kwargs`. So a sampler that compiles through `prepare` only reads `compile_kwargs`, and a library's sampler can still check the backend, as `reject_backend` does in nutpie's sketch.
  - `StepSampler` accepts every argument. With `InlineRunner`, which runs one chain at a time, it raises for `cores > 1` when more than one chain runs. `pm.sample(chains=1, cores=4)` still works, as it does today.
  - nutpie's and blackjax's samplers accept them all too. They run their own warmup, so they have no `step` or `schedule` setting.
  - `SMCSampler` leaves out `tune`, because SMC doesn't tune (see [SMC](#smc)).
- **`StepSampler`'s hooks.**
  - `default_step` is the step used when the user passes none: `assign_steps` for PyMC's samplers. Until the new steps replace the legacy ones, it is `LegacyStep.assign(model)`, the legacy steps `pymc.sample` assigns today (see [Why the current step classes are replaced, not reused](#why-the-current-step-classes-are-replaced-not-reused)). A future step sampler that loops in JAX could return its own NUTS.
  - `check_step` rejects a step the sampler can't run, such as a step that such a JAX sampler can't compile.
- **The type parameters tie a sampler's methods together.**
  - A type checker sees that `NutpieSampler.start` receives the `NutpieRunSpec` that its `setup` returned.
  - It also sees that a sampler's `resume` reads the same checkpoint type its loop saves. That matters most here, because a checkpoint goes into storage and comes back on resume, possibly in another process days later. Without the check, a mismatch would only show up then.
  - Both are invariant, because each is both returned and taken, so `start_sampling` holds a `Sampler[Any, Any]`. The generics help sampler authors, not callers.
- **The checkpoint's type is the sampler's choice, and its codec is how it crosses into storage.**
  - A step sampler's checkpoint is the chain's `ControlPoint`, recorded field by field, so PyMC can read and check its own checkpoints, and nothing is pickled.
  - A library can keep its state as opaque bytes in its own format, for example produced by nutpie's Rust code, in an `OpaqueCheckpoint`. PyMC never reads the bytes, and users who choose that library trust its authors with them.
  - Storage isn't generic. It only ever sees a header (chain, draw, boundary, format) and the `Encoded` payload (see [Storage](#storage)).
  - On resume, `start_sampling` compares the recorded format with the sampler's codec before decoding. So another sampler's checkpoint fails with a clear error, not a decoding crash.
  - PyMC still checks every checkpoint's base fields, because storage depends on them: the position must be that of the last iteration the chain's recorder received. A bad payload can only break its own sampler's resume, never the stored draws.
- **`start` returns at once**, with a `RunHandle` (see [The run handle](#the-run-handle)). A blocking `pymc.sample` waits on it.
- **The capabilities tell the monitor, the storage and the user what the sampler allows.** For example, a progress bar learns whether progress comes per draw or per chunk, and the run handle raises for a control the sampler doesn't have.
  - Most samplers set them as a class attribute. PyMC's samplers take their runner's, because the controls depend on where the chains run. So `capabilities` is a property, read after `for_run`.
- **`setup` isn't a template method.** It could be a fixed sequence of hooks, first choosing, then `prepare`, then building the spec, which would guarantee that `prepare` runs. But that would need a third type parameter, for what a sampler chooses before compiling, such as a step sampler's step and schedule. Checking the result in the conformance kit is simpler.

### What every run produces

Every sampler, internal or external, produces the same events. The conformance kit's `check_sampler` checks a sampler against this list (see [Conformance kit](#conformance-kit)).

For the run:

1. **Start.** `start_sampling` calls `storage.begin(spec, run)` after `setup` and before `start`, or `storage.resume()` before `Sampler.resume`. The sampler calls `monitor.on_start(info)` before any draw.
2. **Each chain's events**, listed below.
3. **Finish**, once every chain has finished or stopped: `storage.finalize(report)`, then `monitor.on_finish(report)`. Nothing reaches storage or the monitor after it.

For each chain, in this order:

1. **One draw per iteration**, labeled with its phase and whether it is warmup. Draws reach storage in iteration order, in batches (`ChainWriter.write`; see [The common output format](#the-common-output-format)). A phase with `record=False` stores none.
2. **Progress and warnings:** progress events at most every `monitor.progress_interval` seconds (`monitor.on_progress`), and a warning for each stat declared with `warning=True` that fires (`monitor.on_warning`). See [Monitors](#monitors).
3. **A phase end**, after the phase's last draw and before the next phase's first. The open batch is written, and a checkpoint saves the values the phase's adapters ended with, the position in the schedule and the state (`monitor.on_phase_end`).
4. **The chain's end**, after its last phase end: a last checkpoint saves the chain's final state, which for a step sampler is the one `step.finalize` gives.

- **Each chain's events come from its `ChainRecorder`**, whichever sampler feeds it (see [The canonical loop](#the-canonical-loop)). So a sampler only produces the run's events itself.
- **Order.** Each chain's events come in the order above. Chains have no order relative to one another.
- **Checkpoints** are saved per chain, only at control points (`ChainWriter.save_checkpoint`): at every phase end and at the chain's end, and whenever the sampler takes one. When one is saved, storage already holds every draw of the chain up to it. Resuming first drops the draws stored after it (`storage.resume`).
- **What depends on the capabilities:**
  - `progress`: progress events come per draw, per chunk, or only at the end.
  - `live_stats=False`: progress events carry no step stats.
  - `streaming_output=False`: each chain's draws arrive only when the sampler finishes, still in order. A crash during the run loses them.
  - `controls`: without `"checkpoint"`, the user can't ask for a checkpoint, and each chain is checkpointed only at its phase ends and its end.
  - A sampler without a `checkpoint_codec` saves no checkpoint at all. At its phase ends and its end it only writes the open batch, so storage doesn't get the tuned values, and its runs can be restarted but not resumed (see [The sampler contract](#the-sampler-contract)).

## Plugins: external steps and samplers

### What an external library provides

An external library implements the same contracts as PyMC does: `Step` for one transition, and `Sampler` for a whole run.

| | Implements | Holds | Runs in | Examples |
|---|---|---|---|---|
| **Step** | `Step`, plus its `State` and `Bundle` | the algorithm's settings | any step sampler: PyMC's, or the library's own | pymc-bart's tree sampler (M8); later, blackjax's kernels |
| **Sampler** | `Sampler`, with its own `RunSpec`, and its own checkpoint format if it saves checkpoints | all of the algorithm's settings, and those of where its loop runs: workers, threads, devices | the library's own runtime | `NutpieSampler`, `BlackjaxSampler`, numpyro's `MCMC` |

- **nutpie runs its whole loop in Rust, so it provides only a `Sampler`.**
  - There is no transition to wrap, so a `Step` would only carry settings. `NutpieSampler` takes nutpie's settings itself and runs its own warmup. Its `NutpieRunSpec` holds nutpie's compiled model.
  - In this sketch, it compiles and initializes through `prepare`, and writes through `ChainRecorder`s. So its own `init` setting, and `model_transform`, `random_seed`, storage and monitors, work as they do with PyMC's samplers. nutpie can also write to its own storage instead (see below).
  - If nutpie later exposes a single transition to Python, it can add a `Step` that PyMC's samplers run, next to its sampler.
- **numpyro's and blackjax's samplers already work this way today.** PyMC compiles the JAX log density for them, computes the starting points and postprocesses the draws (`_sample_numpyro_nuts` and `_sample_blackjax_nuts` in `pymc/sampling/jax.py`). Their adapters move that code out of PyMC, with `prepare` and `ChainRecorder` in place of `_get_batched_jittered_initial_points` and `_postprocess_samples`.
  - `BlackjaxSampler` runs blackjax's window adaptation and then a scan of NUTS draws, both in JAX, as `nuts_sampler="blackjax"` does today (`_blackjax_inference_loop`). So, like nutpie's, it has no `step` or `schedule` setting.
- **blackjax's kernels could later run as `Step`s.** They are already pure `(state, key) -> state` functions, so each could wrap as a `Step` that composes with PyMC's steps in a compound. A step sampler that runs steps in a compiled JAX loop (`lax.scan` over draws, `vmap` over chains) would reuse `StepSampler.setup`. Both are left for the future, with [Lowering the loop](#lowering-the-loop-to-an-accelerated-language-future).
- **Settings follow the library.** Each step and sampler takes typed constructor arguments, named as its library names them. Only the settings that every algorithm shares (`draws`, `chains`, `random_seed`, …) have one PyMC name, and they are `pymc.sample`'s. This is the pattern of the inference-configuration sketch credited under [Initialization](#initialization). A setting the configuration can't use raises.
- **Using PyMC's parts is a choice.** A library's sampler can use PyMC's compilation, initialization, storage and monitors, so that they work as with PyMC's samplers, or bring its own. nutpie can write its draws to its own storage, and blackjax shows its own progress bar. What `storage=` and `monitor=` then mean for it, and how its result still becomes the `DataTree` that `pymc.sample` returns, are open (see [Open questions](#open-questions)).
- **There is one entry point, `pymc.sample`.** A library provides steps and samplers, not a configured object with its own `sample` method, so the same user code works with every library.

Here is an illustrative sketch. The library calls, settings, stats and capability values are placeholders, not nutpie's actual API.

```python
@dataclass(frozen=True, kw_only=True)
class NutpieRunSpec(RunSpec):
    compiled: nutpie.CompiledModel           # used in the calling process only; not recorded
    settings: NutpieSettings


class NutpieSampler(Sampler[NutpieRunSpec, Never]):        # it saves no checkpoints
    name = "nutpie"
    capabilities = SamplerCapabilities(
        controls=frozenset({"pause", "resume", "cancel"}), progress="per_chunk",
        streaming_output=True, live_stats=True)
    accepts = frozenset(
        {
            "draws",
            "tune",
            "chains",
            "cores",
            "random_seed",
            "model_transform",
            "backend",
            "compile_kwargs",
        }
    )    # every shared argument; nutpie's settings, init included, are its constructor's
    # No checkpoint_codec: nutpie keeps no checkpoints in this sketch, so its runs can't be resumed
    stats = {
        "diverging": Stat(np.bool_, arviz_name="diverging", monitor="sum", warning=True),
        "step_size": Stat(np.float64, arviz_name="step_size", monitor="last"),
        ...
    }

    # nutpie's settings, named as nutpie names them: the algorithm's and the loop's,
    # plus PyMC's initialization, which prepare runs; its root holds the initial values
    def __init__(self, *, init: InitStrategy | None = None,
                 target_accept=0.8, low_rank_mass_matrix=False, ...): ...

    def setup(self, model, request):
        reject_backend(request, allowed=("numba", "jax"))
        init = with_root(self.init or SupportPoint(), chains=request.chains)   # one start, which nutpie jitters
        p = prepare(
            model,
            request,
            Bundle=ModelBundle,
            init=init,
            requirements=Requirements(space="unconstrained", gradient=True, values="continuous"),
        )
        positions = p.init_result.positions
        if (positions == positions[0]).all():                 # every chain starts from the same point
            start = dict(initial_point=positions[0])          # nutpie jitters it for each chain, as today
        else:                                                 # e.g. per-chain initvals, a jittered root, Pathfinder
            start = dict(init_point_fn=lambda model, rng, chain_id: positions[chain_id])   # no jitter on top
        compiled = nutpie.compile_pymc_model(p.bundle.model, **start, ...)
        return NutpieRunSpec(
            description="nutpie NUTS",
            bundle=p.bundle,
            init_result=p.init_result,
            schedule=warmup_then_sample(tune=request.tune, draws=request.draws),   # two phases, no adapters
            stats=self.stats,
            seeds=p.seeds,
            compiled=compiled,
            settings=self.settings_for(request),
        )

    def start(self, spec, storage, monitor):
        tune, draws = phase_lengths(spec.schedule)
        run = nutpie.sample(
            spec.compiled,
            tune=tune,
            draws=draws,
            chains=spec.chains,
            seed=spec.seeds[0],
            blocking=False,
            **spec.settings
        )
        recorders = {
            ch: ChainRecorder(
                ch,
                spec,
                self.checkpoint_codec,
                storage.chain_writer(ch),
                monitor,
                storage.draws_per_batch
            ) for ch in range(spec.chains)
        }
        return ExternalRunHandle(
            run, spec, recorders, translate=to_raw_draws, storage=storage, monitor=monitor
        )
```

- **Each chain starts where initialization put it.** nutpie takes either one starting point, which it jitters for each chain with its own seeds, as with today's `initial_points` (`pymc/sampling/mcmc.py:443`), or an `init_point_fn(model, rng, chain_id)` callable that gives each chain its start.
  - When every chain starts from the same point, as with the default `SupportPoint()`, with or without one dict of initial values, `NutpieSampler` passes that point, and nutpie jitters it as today.
  - Otherwise, it wraps the chains' positions in an `init_point_fn` that returns chain `chain_id`'s position. nutpie adds no jitter on top, so each chain starts exactly where initialization put it.
  - So a root with initial values per chain, a jittered root and stages such as Pathfinder work with nutpie. Today, per-chain `initvals` raise with nutpie.
- **`ExternalRunHandle` is a helper, not a contract.**
  - PyMC provides it for a library run that can be polled. It sends `on_start`, feeds each chain's recorder with the run's new draws, and maps the handle's controls to the library's.
  - At the end, it builds the report, and calls `storage.finalize` and `on_finish`.
  - A library whose runtime works differently writes its own `RunHandle`.
- **nutpie doesn't checkpoint in this sketch, so it has no codec**, and its runs can't be resumed (see [The sampler contract](#the-sampler-contract)). If nutpie adds checkpoints, the adapter becomes a `Sampler[NutpieRunSpec, OpaqueCheckpoint]` with `checkpoint_codec = OpaqueCodec(format="nutpie/1")`, for nutpie's own bytes, lists `"stop"` and `"checkpoint"` in its controls, and passes the bytes nutpie's Rust code produces to `recorder.checkpoint(OpaqueCheckpoint(progress=..., data=blob))`, with the chain's position when nutpie took them. It then implements `resume`, which hands each chain's bytes back to nutpie together with the recompiled model. PyMC stores the bytes as one array, and never reads them, but it still knows where each chain was.
- **It records only the base fields**, with the default `record`. A nutpie sampler that resumes would add its settings to the record, as JSON, and rebuild its compiled model from the model, as `setup` does.

### Entry points: plugging in without changing PyMC

An entry point is standard Python packaging metadata. A plugin package declares, in its own `pyproject.toml`:

```toml
[project.entry-points."pymc.samplers"]
nutpie = "nutpie.pymc_adapter:NutpieSampler"
```

A library that provides steps declares them the same way, in the `pymc.steps` group, and one that provides adapters, in the `pymc.adapters` group. If blackjax later provides its kernels as steps, that would be, for example, `blackjax-nuts = "blackjax.pymc_adapter:BlackjaxNUTS"`.

PyMC finds installed plugins with `importlib.metadata.entry_points(group="pymc.samplers")`, by name:

- **Nothing is imported until someone asks for that name.** Discovery reads metadata only.
- **Passing an instance always works too.** `sampler=NutpieSampler(...)` needs no registration.
- **`pm.get_sampler(name)` returns the class a name resolves to**, without building it, so users can configure it: `pm.get_sampler("nutpie")(target_accept=0.9)`. `sampler="nutpie"` is `pm.get_sampler("nutpie")()`.
- **What this buys:**
  - PyMC stops hard-coding the list of external samplers.
  - Version checks and output patching (`_nutpie_meets_min_version`, `patch_nutpie_idata`) move out of `pymc/sampling/mcmc.py` and into the adapters.
  - Anyone can publish a step or a sampler that `pymc.sample` runs, without a PR to PyMC.

### Versioning the extension API

The dependency is on **the contract**, not on PyMC releases.

- PyMC exposes a separate integer, `pymc.api.API_VERSION`. It is bumped only when the extension contracts change, with a deprecation window. The same idea is used by `__array_api_version__` and DLPack versions.
- **`pymc.api` is the one place to import the contracts from.** Each contract is defined in the module it belongs to, such as `pymc.step_methods.base`, `pymc.storage.base` or `pymc.tuning.schedule`, and `pymc.api` re-exports every one of them. A test checks that nothing is missing.
- **The version can be read without importing PyMC.** The build copies `API_VERSION` into PyMC's package metadata, as the name of an entry point in the `pymc.api` group. `pymc/api.py` is the only place the number is written, and `setup.py` parses it without importing PyMC.
- The adapter module imports PyMC lazily, so the plugin library still works without PyMC installed. It reads the version and picks the matching adapter, so introspect-and-dispatch works and there is no permanent dependency:

  ```python
  from importlib.metadata import entry_points

  api = max(int(ep.name) for ep in entry_points(group="pymc.api"))   # or pymc.api.API_VERSION
  NutpieSampler = _SamplerV2 if api >= 2 else _SamplerV1
  ```
- The library's CI runs PyMC's conformance kit against each PyMC version it supports.
- **Where adapters live:**
  - In the library: recommended, because whoever knows the library maintains its adapter.
  - In PyMC: as today.
  - In a third package: also possible.

### Security: protecting entry points from hijacking

**Threat model.**

- Any installed distribution can declare any entry-point name, including `nutpie`. A typosquatted package, or a compromised transitive dependency, could therefore register `nutpie` and take over `pymc.sample(sampler="nutpie")`.
- That is the risk worth defending against.
- An unfamiliar name such as `"jibberish"` is a different case. The user typed it, so asking for it is the user's trust decision.

**What PyMC can't prevent, and why.** A malicious package that is already installed can run code without going through entry points at all:

- at build time, for sdists;
- at every interpreter start, through a `.pth` file;
- whenever it is imported.

From there it could monkeypatch `pymc` directly.

So entry-point checks can't make a compromised environment safe. What they can do:

- make sure a name means what the user thinks it means;
- make collisions loud;
- make provenance visible.

The integrity of the environment as a whole depends on other tools: lockfiles with hashes, trusted publishing and attestations on the package index, and dependency review.

**Failing at install time isn't possible.** Installing a wheel runs no code, and PyMC can't hook into the installation of another package. The earliest point at which PyMC sees a plugin is when it reads installed metadata.

**The resolver.** It applies these rules:

```python
BUILTIN = {"pymc": StepSampler, "smc": SMCSampler}   # a name builds one with its defaults; for_run chooses its runner
RESERVED = {                         # well-known names → the distributions allowed to provide them
    "nutpie": {"nutpie"},
    "numpyro": {"numpyro"},
    "blackjax": {"blackjax"},
}

def resolve_sampler(name: Sampler | str) -> Sampler:
    if isinstance(name, Sampler):                                  # 0. an instance needs no registry
        return name
    return get_sampler(name)()                                     # a name: its default settings


def get_sampler(name: str) -> type[Sampler]:                       # public, as pm.get_sampler
    if name in BUILTIN:                                            # 1. built-ins can't be shadowed
        return BUILTIN[name]
    eps = entry_points(group="pymc.samplers").select(name=name)
    if not eps:
        raise UnknownSampler(name, available=list_samplers())
    providers = {normalize(ep.dist.name) for ep in eps}
    if len(eps) > 1:                                               # 2. duplicate names are an error
        raise AmbiguousSampler(name, providers)                    #    the user passes an instance instead
    (ep,) = eps
    expected = RESERVED.get(name)
    if expected is not None and normalize(ep.dist.name) not in expected:
        raise UntrustedProvider(name, provider=ep.dist.name, expected=expected)   # 3. reserved names are pinned
    if not plugin_policy().allows(name, ep.dist.name):             # 4. optional allowlist
        raise PluginNotAllowed(name, ep.dist.name)
    cls = ep.load()                                                # 5. plugin code is imported only now
    log.info("Sampler %r from %s %s (%s)", name, ep.dist.name, ep.dist.version, ep.value)
    return cls
```

The resolver is backed by three more measures:

- **Nothing loads automatically.**
  - `import pymc` never scans or loads plugins.
  - A default `pymc.sample()` never consults entry points.
  - PyMC never chooses a plugin by itself (no "use nutpie if it's installed").

  This is the difference from systems that auto-load plugins, such as pytest's `pytest11`.
- **Provenance is recorded.** The output's attributes record the distribution name, its version and the object path. This also helps reproducibility.
- **A check command for CI:** `python -m pymc.plugins check` lists every plugin with its provider and fails on collisions or reserved-name violations. The first registry access in a session also warns about reserved-name violations, even for names nobody requested.

**Trusted providers.**
- **Reserved names**, enforced: PyMC pins the rightful owner of the names it knows about, and a mismatch is a hard error.
- **An opt-in allowlist** for locked-down environments, set through configuration or an environment variable such as `PYMC_PLUGINS_ALLOW=nutpie,numpyro`, plus `PYMC_DISABLE_PLUGINS=1`. We can decide on this later on.

We don't warn by default on every plugin that isn't on a PyMC-maintained list because:

- it's annoying
- it implies PyMC vouches for code it might not own or review
- it makes PyMC a gatekeeper for the ecosystem, which works against the first goal of this refactor.

## Conformance kit

### How it is generic

Every `Step` has the same signature. `init` is a pure function of `(state, bundle)`, and so is a chain step's `transition`. A population step's `transition` and every adapter's `update` also take `comm`, which is their only way to reach other chains or members. So the kit can drive any step directly, with no sampler and no processes, by supplying the `comm` itself:

- **One shard: the identity**, as for a population step that runs unsharded.
- **Several shards: a `comm` of the kit's own**, which runs each shard in a thread of one process with its own `clone()` of the bundle, and meets them at a `threading.Barrier` (see [How `comm` works](#how-comm-works)). Cloning is what makes threads safe here (see [Threads: not supported in v1](#threads-not-supported-in-v1)).

The precedent is scikit-learn's `check_estimator` and `parametrize_with_checks`.

```python
from pymc.testing.conformance import parametrize_with_checks, check_sampler

@parametrize_with_checks([RandomWalk(), GHMC(damping=0.9)])
def test_conformance(step, check):
    check(step)

def test_nutpie_sampler():
    check_sampler(NutpieSampler())
```

- Each check is a function `check_x(obj, ctx)`. The kit selects the checks that apply from what the object under test declares: its type (`Step`, `PopulationStep` or `Sampler`), its `requirements`, its `stats` and its `Params`.
- Reference models live in `pymc.testing.reference_models`. Each pairs a model with a way to draw *exact* samples from its posterior:
  - iid normal;
  - a correlated normal with condition number 10³;
  - a bounded variable with a transform;
  - a discrete variable;
  - a mixed model;
  - a target for population steps.

  The kit picks models according to `competence` and `requirements`.
- With fixed seeds the statistical checks aren't flaky: a given seed either always passes or always fails. Tolerances are calibrated to Monte Carlo standard error so that false failures are very rare.

### The checks

| Check | How |
|---|---|
| Contract and types | `init` and `transition` return the declared `State`; the returned stats match the declared names, dtypes and shapes; the step, state and bundle pickle, for workers; the step records as its registry key and arguments, and the state field by field, and both come back equal; an `extendable` step's `finalize` returns its state unchanged. |
| Purity | Snapshot the state, then `transition` the original and the snapshot: the outputs are identical, and an unrelated snapshot is unchanged. |
| Resumability | Record the state mid-run, rebuild it from the record and continue: the result is bitwise identical to an uninterrupted run. This follows from purity. |
| **Invariance** (the important one) | With params frozen, start M chains (e.g. 2,000) from **exact** draws of the reference posterior, plus exact auxiliary state such as GHMC's momentum. Run k steps. The M end points must still follow the posterior: per-coordinate KS tests and tests of mean and covariance, Bonferroni-corrected. It needs no convergence, so it is cheap and catches most bugs. |
| Joint distribution test | Geweke's "getting it right" test: on a model whose data can be simulated, alternate between drawing data given θ and applying the step to θ given the data. θ's marginal must match the prior. |
| Adapters | Pure; frozen in non-adaptive phases; a covariance adapter recovers a known covariance on a Gaussian. For `validity="diminishing"`, the parameter changes shrink as declared. |
| Population (SPMD) | Runs with 1, 2 and 3 shards agree; the group's hyperparameters and RNG are identical on every shard; a group checkpointed on 2 shards resumes on 3 with the same draws. |
| Composition | Invariance still holds inside a compound step alongside a reference step. |
| Storage | Draws and checkpoints round-trip; after a simulated crash, `resume` reproduces an uninterrupted run, also from a checkpoint taken at a phase end; a `ChainWriter` pickles when `worker_writes` is set; a second run on a locked storage raises; `to_datatree()` includes the run record and each chain's latest checkpoint, and survives `to_netcdf` and `to_zarr`; nothing it stores is pickled, except under `allow_pickle`; what `capabilities` excludes, such as varying shapes, raises. |
| Samplers | Setup honours the shared settings the sampler accepts, and its own: the initialization root's initial values reach the starting points, `model_transform` reaches the bundle, and the same `random_seed` gives the same draws. An argument outside `accepts` raises before setup. A bad schedule raises before anything is compiled. The controls listed in `capabilities` work (pause stops progress; cancel leaves valid partial output). The run's events arrive in order. Translated batches validate against `RawDraws`. Draw counts match. For a sampler with a codec: checkpoints decode with it, into the sampler's `ChainCheckpoint` subclass, with the position stored in their header; a checkpoint of another format raises before decoding. For one without: resuming its run raises `UnsupportedControl` before storage drops any draw, and the kit reports that its runs can't be resumed. For a sampler with `extend`: a run extended by k draws gives the same draws as one whose schedule had the extra phase from the start, also after a crash during the extension. |
| Calibration (optional, heavy) | SBC. |

The kit builds on `StepMethodTester` in `tests/helpers.py`, which already round-trips `sampling_state`.

# Part III: Inside PyMC

This part is for PyMC's maintainers. It starts with the plan, the milestones M0 to M8 and their rationale. It then describes every component in turn: how `start_sampling` runs a request, steps and their states, compiled bundles, initialization, adaptation and schedules, the output path to storage and monitors, how PyMC's samplers and runners run the chains, cross-chain communication, and SMC.

## Concrete plan and internal milestones

The milestones are ordered by dependency, and each one leaves `main` releasable. **`pymc.sample` stays blocking and synchronous throughout, and keeps returning its results as it does today.** Most of its current arguments are absorbed by components. They keep working, with a deprecation warning, until they are removed; see [Backwards compatibility](#backwards-compatibility).

| Milestone | Scope | Depends on | Exit criteria |
|---|---|---|---|
| **M0** Contracts | The extension contracts: the dataclasses and ABCs that steps, samplers, storages and monitors implement. Each is defined in the module it belongs to and re-exported from `pymc.api`, with `API_VERSION = 0`, which is also published as package metadata. PyMC's own implementations, such as `StepSampler`, `ControlPoint`, `ChainRecorder` and the concrete bundles, and the population tier, apart from `Comm`, come with the milestones that build them. So do the contract methods whose default needs those: `Sampler.record`, `StoredRun.decode` and `OnBlock`'s binding check, and `CompiledBundle.clone` with the first code that calls a bundle from several threads. M0 also has contracts that are easy to miss: the `Comm` ABC (`pymc.comm.base`), with `rank`, `size`, `allreduce` and `allgather`, which `Adapter.update` takes; `check_space` and `SpaceMismatchError`; `VarSpace.ndim_supp`, `ModelSpace.ravel` and `unravel`, and `OutputLayout`'s `dims` and `data`; and the checks of `Sampler.__init_subclass__`. `Step.stats` and `Step.requirements` aren't `ClassVar`s, because `LegacyStep` sets them per instance. Moving the algorithm's settings into the sampler changes two contracts already written: `SampleRequest` loses `step`, `initvals`, `init` and `schedule`, and `Sampler.capabilities` becomes a property, next to the new `Sampler.for_run`. `SampleRequest` also gains `backend`. No behaviour change. | — | The types import, and this document matches them. |
| **M1** Canonical loop | `StepSampler`, with the algorithm's settings, on `InlineRunner`; the phase and schedule machinery; PyMC's bundles and `ModelBundleCache`; the `SupportPoint` root; `IdentityComm` and `IDENTITY`; a `LegacyStep` adapter so every existing `BlockedStep` runs in the new loop, with today's step methods moved to `pymc/step_methods/legacy/`; the v7 `Metropolis`, tuned by `MetropolisTune`; conformance kit v0 (contract, purity, resumability, invariance). | M0 | Every legacy step except DEMetropolis samples through `StepSampler` on `InlineRunner` via `LegacyStep`, and reproduces `pymc.sample(cores=1)` bitwise: draws, warmup and stats, also with `step=None`. The v7 `Metropolis` passes conformance kit v0, and reproduces legacy `Metropolis` bitwise when both use the same log-density function. |
| **M2** HMC split *(optional)* | NUTS and HMC ported as stateless steps. `DualAveraging`, `WindowedDiag`, `WindowedFull`, … extracted from `QuadPotential*`. `InitStrategy`, plus translation of the `init=` strings. | M1 | Posterior regression tests match legacy NUTS. Every legacy `init` string maps to an initialization plus NUTS's `mass_matrix_adapter`. |
| **M3** Output and monitoring | `RawDraws`, `DrawBatch` and bundle `postprocess`. The `Storage` and `Monitor` base classes and their contracts, finalized here. One storage over today's trace backends, `TraceStorage`, which writes each chain through the backend's `IBaseTrace`: `NDArray`, behind `MemoryStorage`, the default, which replaces M1's; `ZarrTrace`, behind `ZarrStorage`; and mcbackend. It keeps the run record and the sampler state over any of them (see [Storage](#storage)). The backends change to fit: they record the values the bundle's `postprocess` gives instead of compiling their own point function, they take the stats a step declares, `NDArray` stores stats with a shape, and `ZarrTrace` keeps the run record and checkpoints in its `_sampling_state` group. `check_schedule` requires recorded warmup phases before the kept ones. Monitors: a progress bar and log lines matching today's, a `FileMonitor` that is the default in non-interactive sessions, and the adapter that keeps `callback=` working during its deprecation. | M1 | Steps run through `LegacyStep` produce the same `DataTree` on the old and new output paths. The default output equals `pymc.sample`'s. Every backend, through `TraceStorage`, passes the kit's storage checks, including the checkpoint round trip. Stores written by today's `pm.sample(trace=ZarrTrace(...))` load. Without a terminal (a batch job), the default monitor writes progress to a file. |
| **M4** Process runner and non-blocking API | `ProcessRunner` with free-running workers; `RunHandle` with pause, resume, stop, cancel and checkpoint; resume from storage, including after a crash; extending a finished run; `setup_sampling`, `start_sampling` and `sample_async`. `pymc.sample` is routed through the new stack: still blocking, still returning a `DataTree`, with the superseded arguments translated under a deprecation warning, `step`, `init` and `initvals` into `sampler=StepSampler(...)` among them. | M3; M2 if included | The test suite passes on the new stack. With legacy steps and the same seed, the new stack reproduces today's draws. A run resumed after `stop()`, or after its process was killed, is bitwise identical to an uninterrupted one (same machine and backend). |
| **M5** Plugins and external samplers | The entry-point registry with its security rules; adapters for nutpie, numpyro and blackjax, each providing its library's `Sampler`, which runs the whole loop, warmup included; `nuts_sampler=` deprecated in favour of `sampler=`; sampler conformance checks. | M3, M4 | The deprecated `nuts_sampler="nutpie"` and `sampler="nutpie"` produce the same run. The three adapters pass the kit. |
| **M6** Population tier and SMC | The process `Comm`, and `Comm.exchange` once its semantics are designed; consistent cuts, ChEES, and DEMetropolis moved off `PopulationStepper`. `SMCSampler`, with its batched `TemperedBundle`, on PyMC's runners, with `sample_smc` as a wrapper. | M4 | `sample_smc` results match legacy, and an SMC run resumed after `stop()` matches an uninterrupted one. DEMetropolis matches the target where legacy is biased, such as the variance of `Normal(0, 1)` with 3 chains (see [What PyMC does today](#what-pymc-does-today)). Runs with 1, 2 and 3 shards agree. |
| **M7** API version bump | Consolidate the classes and API, and bump `API_VERSION = 1`. | All previous | Have internal agreement on the API. |
| **M8** Plugin documentation and pymc-bart | A guide for developers who want their library to work with PyMC: when to provide a `Step` and when a `Sampler`, the contracts each must meet, entry points, checkpoint codecs, dispatching on `API_VERSION`, and running the conformance kit in their own CI. pymc-bart ported to the plugin interface, together with its maintainers, as the first external `Step`. | M5 for the port; M7 for the guide | The guide documents `API_VERSION = 1`, and its examples run in PyMC's CI. pymc-bart samples through the new stack with no BART-specific code in PyMC, passes the kit, matches the current pymc-bart's results, and its runs can be stopped and resumed. |
| *Not included, but made possible for the future* | A thread-based sampler (free-threaded Python); loops lowered to JAX or numba; blackjax's kernels as `Step`s; one SMC run split across workers; mixing chain and population steps in one compound; steps that change the model during a run; automatic, model-tuned step assignment. | — | — |

**If M2 is left out**, NUTS and HMC keep their adaptation inside `QuadPotential*` and run through `LegacyStep`. `LegacyStep` maps the end of the warmup phase to today's `stop_tuning()`. The `init=` strings keep going through today's `init_nuts`. Everything else still works, because M3–M6 don't depend on M2. What waits for M2 is composable adaptation for HMC: custom schedules and adapters, and `InitStrategy` objects passed to `init=`.

**Where the code lives.**

- **Today's step methods move to `pymc/step_methods/legacy/`** in M1. Each old module path, such as `pymc/step_methods/metropolis.py`, is a shim that is the legacy module itself, so imports, `mock.patch` targets and pickles keep working.
- **New steps live in `pymc/step_methods/v7/`**, such as the v7 `Metropolis`. The contracts stay in `pymc/step_methods/base.py`, `params.py` and `covariance.py`.
- **At the switch-over, in M4 or M7, the v7 modules move up.** An alias table in the registry keeps records written under `pymc.step_methods.v7.*` decoding (see [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)).
- **`pymc/sampling` is grouped by what runs:** `step/` holds the canonical loop and `StepSampler`, and later `smc/` holds SMC's. Where it runs is in `runners/`: `inline.py`, and `process.py` in M4. The parts every sampler shares are at the top: `codec.py`, `prepare.py`, `recorder.py` and `run.py`.
- **`pymc/testing` becomes a package**, with `reference_models.py` and `conformance.py` (see [Conformance kit](#conformance-kit)).

## Rationale

The first, **M0**, most important thing that we need to do is to establish an internal consensus on where we are going and how we plan to get there. That's why I propose starting by defining the APIs for the new classes as contracts that future implementation must uphold. If we find that the API was limiting in some way, we can extend it. That's why **M0** sets out with `API_VERSION = 0` and **M7** finally consolidates into the final API that works and we are satisfied with. Potential future changes will have to bump the `API_VERSION` further up. At the end of the phase, we have no extra functionality.

The next thing, **M1**, that I propose is to have a working `Sampler` that is not asynchronous nor runs in the background with multiple processes, and then build `Step`s, their `State`s, compiled bundles, and simple `Storage`, and `Monitor`s that use that. We will also write a set of tests that will measure how much of the planned contract is covered by the classes. At the end of the phase, we have no extra functionality.

After that, we start with the heavy work of **M2** and **M3**:

- Porting step methods (M2)
- Splitting adaptation and initialization (M2)
- Adapting the backends to use the new `Storage` protocol (M3)
- Adapt the `Monitor` classes to conform with the protocol (M3)

At the end of the phase, we still have not exposed the new internal API to `sample` and can't show any added functionality

Then **M4** builds support for the more sophisticated `Sampler` loops: concurrency of workers (like what we have with `pymc.sampling.parallel` now), enabling communication between the main process and the worker processes, enable pausing, non blocking and resuming sampling. This is the phase at which we bring our new stack in to `pymc.sample` and the pause, resume, non blocking sampling will become available for internal samplers that don't rely on population steps.

**M5** wraps the external samplers and defines the way that external libraries register their sampler into `pymc`. We can coordinate with `nutpie` and maybe `blackjax` about how they can register their entry points, but in practice, at the end of the phase, the external samplers should be made available to `sample` through a simpler interface.

**M6** ties the last piece of MCMC with population samplers and a cross chain communication protocol. So SMC should become integrated into `sampling` at the end of this milestone.

**M8** opens the door for other libraries. Up to M5, every adapter is a whole-loop `Sampler` that we write ourselves or in close coordination (nutpie, numpyro, blackjax), so the contracts are only explained in this roadmap and in the code. M8 writes the guide that a library author reads instead: whether to provide a `Step` or a `Sampler`, what each one must do, and how to test it with the conformance kit. The guide documents `API_VERSION = 1`, so it waits for M7. Otherwise we would be documenting contracts that are still moving.

The pymc-bart port is the first external `Step`, and the first real test of the guide. It doesn't have to wait for M7: it can start once M5 lands, so what we learn from it reaches M7's consolidation. It exercises things the v1 adapters don't:

- **Automatic assignment of a plugin's step.** Today, BART variables get their step without the user passing `step=`. So `assign_steps` must also consider steps that a plugin registers.
- **State that isn't a fixed-size vector.** BART's state is its trees. Today they're kept in a `multiprocessing.Manager` list on the BART op (`all_trees`), so the worker processes can share them. In the new design they belong in the step's state and its outputs, so they reach storage, survive a resume and need no manager process.
- **A model that reads the sampler's output.** Posterior predictive sampling of a BART variable reads the trees from the op (`BARTRV.rng_fn`). So the port has to decide how `sample_posterior_predictive` finds them in the result instead.
- **A plugin's block inside a compound step.** BART's step usually runs next to NUTS, which samples the model's other variables.

## How the pieces fit

```
                            user code
                                │  pymc.sample (blocking) / start_sampling / sample_async
                                ▼
     arguments ──► SampleRequest, and the Sampler: sampler=, with the algorithm's settings; else StepSampler()
                                │  for_run: PyMC's samplers choose their runner from cores and chains
┌──────────────────── Sampler.setup, in the calling process ─────────────────────┐
│ validate first: a step sampler checks its Schedule against its Step            │
│ prepare, shared by every sampler:                                              │
│   Model ──model_transform──► CompiledBundles: the sampler's and each stage's   │
│   init pipeline (root >> stages) ──draw──► InitResult: positions + approx.     │
│ step samplers: Step.default_params(bundle, InitResult) ──► StepStates          │
│ other samplers: what their library needs, e.g. nutpie's compiled model         │
└───────────────────────────────────┬────────────────────────────────────────────┘
                                    │ RunSpec: StepRunSpec, SMCRunSpec, NutpieRunSpec, ...
                                    ▼ in a PreparedRun, from setup_sampling; its start() calls storage.begin, then
Sampler.start(spec, storage, monitor) ──► RunHandle  (progress, pause, stop, cancel, result)
   StepSampler runs the canonical loop for each chain, or each group of coupled chains,
   on its runner: in the calling thread (InlineRunner) or in worker processes (ProcessRunner):
     state, stats, signals = step.transition(state, bundle)
     adapters turn signals into new params
   any other sampler runs its own loop: SMC's stages, on the same runners, or a library's
   either way, each chain's ChainRecorder (or each shard's) sends
     RawDraws ──► bundle.postprocess ──► DrawBatch ──► ChainWriter.write, one batch at a time
     events   ──► Monitor
```

| Component | Role | Written by |
|---|---|---|
| `Step` | Configuration plus a stateless transition: `transition(state, bundle) -> (state, stats, signals)` | PyMC; extension authors |
| `StepState` | Everything that changes between steps: position, tunable parameters, values derived from the position, RNG | step author |
| `CompiledBundle` | The compiled callables a step needs, plus a description of the space they work in | step author, usually by reusing a PyMC bundle |
| `InitStrategy` | One stage of the initialization pipeline, which yields the starting positions and an optional approximation of the posterior | PyMC, users |
| `Adapter` | Tunes one parameter field from the step's signals | PyMC, users |
| `Phase`, `Schedule` | Which adapters run, for how long, and whether the draws count as warmup | PyMC (defaults), users |
| `StopCondition` | When a phase ends: iterations, ESS, wall-clock time | PyMC, users |
| `Sampler` | Holds an algorithm and all its settings; sets up a run (`setup` → `RunSpec`) and runs its loop, on a runner or inside an external library | PyMC; extension authors |
| `Runner` | Where PyMC's samplers run their chains: in the calling thread or in worker processes. It drives each chain's generator and implements the controls | PyMC |
| `RunSpec` | Everything a run needs, as `setup` returns it. Every sampler's spec extends one base class, which storage and monitors read | sampler author |
| `RunHandle` | The user's view of a running sampler | sampler |
| `ChainRecorder` | Carries the draws of one chain, or of a shard's chains, to storage, and their events to the monitor, the same way for every sampler | PyMC |
| `RawDraws`, `DrawBatch` | A batch of one chain's consecutive draws: as the sampler emits it, and after postprocessing, as storage writes it | sampler; bundle |
| `Storage`, `Monitor` | Where draws and checkpoints go; how progress is reported | PyMC, users |

## How `start_sampling` runs a request

### Body

`setup_sampling` chooses the sampler, and the sampler does the rest. It never needs to know what a step is. `start_sampling` is `setup_sampling(...).start()` (see [Setting up and starting separately](#setting-up-and-starting-separately)).

```python
def setup_sampling(draws=1000, *, model=None, **arguments) -> PreparedRun:  # We will standardize the **arguments during the implementation and avoid kwarg unpacking
    model = modelcontext(model)

    # 0. Turn shorthands and deprecated arguments (with a FutureWarning) into components, such as
    #    step= into sampler=StepSampler(step=...); raise on conflicts with explicit components
    request = request_from_arguments(model, draws=draws, **arguments)     # → SampleRequest

    # 1. Resume: storage that already holds a run supplies everything except the model
    if request.storage is not None and (stored := request.storage.resume()) is not None:   # locks; drops later draws
        reject_conflicts(stored, request)           # also a sampler that sets the algorithm's settings
        sampler = resolve_sampler(request.sampler or stored.run.sampler_name)
        checkpoint = stored.decode(sampler.checkpoint_codec)   # raises for another sampler's format
        spec = sampler.resume(model, checkpoint)    # rebuilds the bundle; checks its fingerprint
        sampler = sampler.for_run(request.cores, spec.chains)  # the runner may differ from the first run's
        storage, resumed = request.storage, True
    else:
        # 2. The sampler: sampler=, else PyMC's StepSampler(); a name goes through the plugin registry
        sampler = resolve_sampler(request.sampler if request.sampler is not None else StepSampler())
        reject_unaccepted(request, sampler.accepts)   # raises for an argument the sampler doesn't use
        request = request.replace(chains=request.chains or sampler.default_chains(request.cores))
        sampler = sampler.for_run(request.cores, request.chains)   # PyMC's samplers choose their runner, as today
        check_capabilities(sampler)                 # without a checkpoint_codec, no "stop" or "checkpoint"

        # 3. The sampler's setup: validation, compilation, initialization, the starting states
        spec = sampler.setup(model, request)
        storage, resumed = request.storage or default_storage(model, spec.bundle.space), False

    monitor = request.monitor if request.monitor is not None else default_monitors(request.progressbar, storage)
    return PreparedRun(sampler, spec, storage, monitor, resumed)


class PreparedRun:
    def start(self) -> RunHandle:
        # 4. Output: a resumed run's storage already holds its record
        if not self.resumed:
            self.storage.begin(
                self.spec, run_record(self.sampler, self.spec)
            )
        return self.sampler.start(self.spec, self.storage, self.monitor)
```

PyMC's MCMC sampler is `StepSampler`. Its settings are the algorithm's, and its `setup` reads them from `self`, and only the settings every algorithm shares from the request. Its other methods are in [The sampler contract](#the-sampler-contract).

```python
class StepSampler(Sampler[StepRunSpec, ControlPoint]):
    checkpoint_codec = StepCheckpointCodec()     # "pymc/1"

    def setup(self, model, request):
        # 1. The step
        step = self.step or self.default_step(model)      # assign_steps(model) for PyMC's samplers
        self.check_step(step)                             # raises for a step this sampler can't run

        # 2. Schedule, validated before anything that takes a while: compilation, then
        #    initialization (ADVI, Pathfinder). It needs the step and the init strategy, not the bundle.
        # SupportPoint() first if missing; raises for initial values given per chain that don't
        # match the number of chains
        init = with_root(self.init or step.default_init(), chains=request.chains)
        if self.schedule is None:
            schedule = default_schedule(step, tune=request.tune, draws=request.draws)
        else:
            # Raises if draws= or tune= was passed (request.given), or a block sets an
            # adaptation setting, such as NUTS(target_accept=0.9)
            reject_schedule_conflicts(request, step)
            schedule = self.schedule
        # Raises for an adapter that doesn't fit the step, the initialization or the sampler,
        # and for a phase without a bound (see "Validation")
        check_schedule(schedule, step, init, self.capabilities)
        check_recordable(step, schedule)            # the step, its State class and the adapters
        schedule = resolve_blocks(schedule, step)   # → ResolvedSchedule, with each block's position

        # 3. Compilation and initialization, shared by every sampler
        p = prepare(
            model,
            request,
            Bundle=step.Bundle,
            vars=step.vars,
            requirements=step.requirements,
            init=init,
        )

        # 4. The starting states: one per chain, or, for a population step, one per group,
        #    whose members are the group's chains (see "Population steps")
        params = step.default_params(p.bundle, p.init_result)
        if isinstance(step, PopulationStep):
            states = {
                group: step.State.new(
                    position=p.init_result.positions[list(group)],   # (members, ndim)
                    params=params,
                    rng=group_rng(p.seeds, group),                   # the same stream on every shard
                    members=group,
                    member_rngs=tuple(p.rngs[ch] for ch in group),
                ) for group in step.groups(request.chains)
            }
        else:
            states = {
                (ch,): step.State.new(
                    position=p.init_result.positions[ch], params=params, rng=p.rngs[ch]
                ) for ch in range(request.chains)
            }
        return StepRunSpec(
            description=describe(step),
            bundle=p.bundle,
            init_result=p.init_result,
            schedule=schedule,
            stats=step.stats,
            seeds=p.seeds,
            step=step,
            states=states,
        )
```

Every sampler's `setup` calls `prepare`, PyMC's included:

```python
def prepare(model, request, *, Bundle, vars=None, requirements, init, per_chain=1) -> Prepared:
    # 1. Compile once, in this process: the sampler's bundle and one per initialization stage,
    #    all from the same transformed model, through one cache
    bundles = ModelBundleCache(                                # PyMC's BundleCache, over the step's variables:
        model,                                                 # each graph built once, each function compiled once
        transform=request.model_transform,
        compile_kwargs=request.compile_kwargs,
        vars=vars,
    )
    bundle = bundles.get(Bundle)                               # backend= already folded in
    check_space(requirements, bundle.space)

    # 2. Initialization, before any state exists
    rngs = get_random_generator(request.random_seed).spawn(request.chains)   # one stream per chain, as today
    seeds = [rng.integers(2**30) for rng in rngs]              # as today; the chains continue on rngs
    if not init.root:
        init = SupportPoint() >> init
    dist = init(bundles, None, seed=seeds[0])                  # a pipeline is a stage; it seeds its own stages
    positions = (
        dist.draw(seeds) if per_chain == 1                     # (chains, ndim)
        else np.stack([dist.draw(spawn_seeds(seed, per_chain)) for seed in seeds])   # SMC: (chains, per_chain, ndim)
    )
    init_result = InitResult(positions=positions, approximation=dist.approximation)
    return Prepared(bundle=bundle, init_result=init_result, rngs=rngs, seeds=tuple(seeds))
```

**Seeds are derived exactly as today** (`pymc/sampling/mcmc.py:921-922`). Each chain's generator first gives one integer seed, and initialization uses only those seeds. The final draw gives chain i the i-th seed. The pipeline runs once for all chains, with the first chain's seed, and gives each of its stages a seed of its own from it (see [Drawing the starting positions](#drawing-the-starting-positions)). Each chain then continues on its own generator. This is what lets legacy steps on the new stack reproduce today's draws for the same seed, which is an exit criterion of M4.

The flow is the same for PyMC's samplers and for external libraries. Only `setup` and `start` differ.

- **A library whose transitions PyMC's samplers can run provides `Step`s.** If it wants to run them in its own loop as well, it also provides a step sampler. No library does this in v1.
- **A library that runs its whole loop, such as nutpie, numpyro or blackjax, provides only a `Sampler`**, with its own `RunSpec`. Its `setup` calls `prepare` with its own bundle and requirements, so its initialization, `model_transform` and `random_seed` work as they do with PyMC's samplers. See [Plugins: external steps and samplers](#plugins-external-steps-and-samplers).
- So `pm.sample(sampler="nutpie")` and the deprecated `pm.sample(nuts_sampler="nutpie")` resolve to the same run. `pm.sample(sampler="nutpie", step=...)` raises, because the deprecated `step=` can't be combined with `sampler=`, and nutpie's sampler has no step setting anyway.

## Steps

### Why the current step classes are replaced, not reused

Today's step methods (`BlockedStep`, `ArrayStepShared`, `GradientSharedStep` and their subclasses) already have some of the pieces a `Step` needs:

- a `competence` classmethod;
- declared `stats_dtypes_shapes`;
- a `sampling_state` property that can be read and written.

What they lack is a separation between **configuration**, **state** and **compiled functions**. All three live on one mutable object, which the sampling loop drives through side effects.

**Holding a compiled `logp_dlogp` is not the problem in itself**: holding compiled callables is exactly what a `CompiledBundle` does. The problems are how that function is built and fed (points 1 and 2 below), and the state stored alongside it (points 3 to 7).

1. **Compiled at construction, from a model.**
   - `GradientSharedStep.__init__` calls `modelcontext(model)` and `model.logp_dlogp_function(...)` (`pymc/step_methods/arraystep.py:189-205`).
   - `Metropolis.__init__` builds its `delta_logp` function from `model.logp()` (`pymc/step_methods/metropolis.py:262-263`).

   So a step can't exist without a model, and compile options are fixed when the object is created. Configuration such as `target_accept`, the compiled functions, and references to the model travel together as one object.

2. **Conditioning on other blocks through hidden shared variables.** In a compound step, each block conditions on the others by writing into shared variables inside its compiled function:
   - Before every `astep`, `ArrayStepShared.step` calls `shared_var.set_value(point[name], borrow=True)` for each variable of the other blocks (`arraystep.py:107-111`).
   - For gradient-based steps, those shared variables are the `_extra_vars_shared` of the `ValueGradFunction` (`pymc/model/core.py:234-279`).

   The output of `astep(q0)` therefore depends on values that are in neither its arguments nor `sampling_state`. Two callers sharing the function overwrite each other's values. This is the specific sense in which the link to the compiled function is stateful.

3. **Evolving state stored as attributes.**
   - Metropolis keeps `scaling`, `steps_until_tune` and `accepted_sum` on the instance.
   - HMC keeps the dual-averaging state in `self.step_adapt`, the mass-matrix estimate inside `self.potential`, and counters such as `iter_count` and `_num_divs_sample` (`pymc/step_methods/hmc/base_hmc.py:155-191`).

   `sampling_state` was retrofitted to copy those attributes in and out, and its dataclasses mix every kind of field. `MetropolisState`, for example, holds all of these side by side (`metropolis.py:125-140`):
   - evolving state: `scaling`, `accepted_sum`;
   - configuration: `tune_interval`;
   - the tuning flag: `tune`;
   - derived constants marked `frozen`: `discrete`, `elemwise_update`, `mode`.

4. **One instance reused across chains.** Because the object *is* the state, extra bookkeeping is needed to keep chains apart:
   - Sequential sampling saves `step.sampling_state` and restores it before every chain (`pymc/sampling/mcmc.py:1423-1435`).
   - `setup_chain` documents that implementations "must reset any per-chain state instead of accumulating it" (`compound.py:233-238`).
   - Metropolis-family steps also carry `_untuned_settings` and `reset_tuning()` to undo their own adaptation.

   Missing any of this leaks state from one chain into the next.

5. **Tuning fused into the step.** The step knows whether it is tuning: `self.tune`, `stop_tuning()`, `setup_chain(rng, tune, draws)`. It also adapts itself inside `astep`:
   - Metropolis rescales its proposal every `tune_interval` steps.
   - HMC calls `self.step_adapt.update(...)` and `self.potential.update(...)` (`base_hmc.py:243-244`).

   Changing the adaptation means subclassing the step or the potential.

6. **Randomness held in more than one place.** The step holds `self.rng`, which `setup_chain` sets, and HMC gives its potential a second generator, `rng=self.rng.spawn(1)[0]` (`base_hmc.py:186`).

7. **Cross-chain data through object references.** Population steps call `link_population(population, chain_index)` and keep a reference to a list that `PopulationStepper` overwrites on every iteration (`arraystep.py:154-165`). That only works if every chain can see the same Python list: either all chains run in one process, or the stepper sends every chain's point to every other chain, which is the O(chains²) broadcast it does today.

8. **Constructors that return another type.** When `blocked=False` and several variables are given, `BlockedStep.__new__` returns a `CompoundStep` instead of an instance of the class, and `__getnewargs_ex__` exists so that this still pickles (`compound.py:132-206`). That's convenient, but a contract built on it can't promise that `Metropolis(...)` returns a `Metropolis`.

**Why replace the classes instead of refactoring them in place**

Fixing these problems changes the contract that every subclass relies on:

- `astep(q0)` would need the state as an argument;
- `self.tune` and `stop_tuning()` would disappear;
- `ArrayStepShared(vars, shared)` would stop taking shared variables;
- `link_population` would go away.

Third-party code, such as pymc-extras and user-defined steps, subclasses these classes, so changing them in place breaks every subclass at once. And making a step stateless means rewriting every `self.scaling` as `state.params.scale` anyway.

A parallel hierarchy avoids both problems:

- **Existing steps keep working unchanged** through `LegacyStep` (M1), including user-defined and pymc-extras steps, while they are ported.
- **Steps are ported one at a time:** `Metropolis` in M1, in `pymc/step_methods/v7/`, then NUTS and HMC in the optional M2.
- **The numerical cores are reused, not rewritten:** proposal distributions, `metrop_select`, the leapfrog integrator and NUTS tree building, the slice logic, `competence`, and the `stats_dtypes_shapes` declarations, which become `stats`. The one structural change inside them is that the integrator receives the inverse mass matrix as a parameter instead of holding a stateful potential.
- **The old classes are retired on their own schedule**, once their replacements exist.

**What `LegacyStep` can and can't do**

`LegacyStep` lets the new loop run an unmodified legacy step:

- **`LegacyStep(step)` wraps a legacy step object that the user built.** `LegacyStep.assign(model)` stands for `step=None`: it records the classes that `assign_step_methods` picks, and `bind(...)` builds the legacy object after initialization, as `pymc.sample` does. `StepSampler.setup` calls `bind` after `prepare`, before it builds the starting states.
- **Its default initialization is `pymc.sample`'s.** For a model that NUTS covers entirely, it is `SupportPoint(jitter=True)`, and `bind` builds NUTS with a `QuadPotentialDiagAdapt` started from the mean of the starting points, which is `init="jitter+adapt_diag"`. Otherwise it is `SupportPoint()`.
- **The legacy object itself serves as the state.** Each chain's state holds its own copy, which `init` makes, so chains never share one. It is pickled whole at checkpoints. This is the one place where storage holds pickled data, so resuming such a run needs an explicit opt-in (see [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)).
- **The end of warmup maps to `stop_tuning()`.** Its default adapter, `LegacyTuning`, proposes `tune=True` during warmup and finalizes to `False`, and the next transition calls `stop_tuning()`.
- **The step's own adaptation runs exactly as before.**
- **Stats are merged as `MultiTrace` merges them**, with today's ArviZ renames: `model_logp` → `lp`, `mean_tree_accept` → `acceptance_rate`, `depth` → `tree_depth` and `tree_size` → `n_steps`. `tune` is dropped, because phases carry it. So `LegacyStep` sets `stats` and `requirements` per instance, which is why neither is a `ClassVar` in [The contract](#the-contract).

What it can't do:

- It can't take adapters from a schedule.
- It can't run with a `model_transform`, because legacy steps compile their own functions. `check_request` raises for it, before anything is compiled.
- It raises for population steps, so DEMetropolis waits for M6.

### The contract

```python
class Step(ABC, Generic[StateT, BundleT, ParamsT, SignalsT]):
    # Set as class attributes, but not declared ClassVar: a ClassVar can't hold a type variable
    State: type[StateT]
    Bundle: type[BundleT]
    Params: type[ParamsT]                    # what adapters may tune
    Signals: type[SignalsT]                  # what each step offers to adapters
    # Not ClassVar either: a step that wraps another, such as LegacyStep, sets them per instance
    stats: Mapping[str, Stat]                # every statistic transition() returns
    requirements: Requirements
    adaptation_settings: ClassVar[tuple[str, ...]] = ()   # settings that only configure default_adapters
    default_tune: int = 1000                 # tuning iterations when tune=None
    extendable: ClassVar[bool] = True        # a finished run can go on; False if finalize changes the state

    def __init__(self, vars=None, **config): ...         # immutable configuration only

    # Setup
    @classmethod
    def competence(cls, var, has_grad) -> Competence: ...
    def default_params(self, bundle: BundleT, init_result: InitResult) -> ParamsT: ...
    def default_init(self) -> InitStrategy: ...                        # a stage or a pipeline
    def default_adapters(self) -> tuple[Adapter | OnBlock, ...]: ...   # bound to this step's own fields

    # Sampling: pure functions of (state, bundle); a population step's transition also takes comm
    def init(self, state: StateT, bundle: BundleT) -> StateT: ...
    def structure(self, state: StateT) -> Hashable | None: return None   # for models that change
    def transition(self, state: StateT, bundle: BundleT) -> tuple[StateT, Stats, SignalsT]: ...
    def is_finished(self, state: StateT) -> bool: return False
    def finalize(self, state: StateT, bundle: BundleT) -> StateT: return state   # saved at the end


@dataclass(frozen=True)
class Stat:
    dtype: np.dtype
    shape: tuple[int | None, ...] = ()
    arviz_name: str | None = None      # e.g. "diverging", "tree_depth", "energy"
    monitor: Literal["last", "sum", "mean"] | None = None   # shown in progress; how to summarize it
    warning: bool = False              # e.g. divergence details, routed to the monitor's warnings


@dataclass(frozen=True)
class Requirements:
    space: Literal["unconstrained", "any"] = "any"
    gradient: bool = False
    values: Literal["continuous", "discrete", "any"] = "any"


class SpaceMismatchError(ValueError): ...      # a bundle's space doesn't meet a step's requirements


def check_space(requirements: Requirements, space: ModelSpace) -> None: ...   # raises SpaceMismatchError
```

These are all in `pymc.step_methods.base`, `check_space` included (see [The space a bundle works in](#the-space-a-bundle-works-in)).

**Rules**

1. The step object holds configuration only (`target_accept`, `max_treedepth`, …). It never caches anything computed during sampling. It must be picklable, to reach worker processes, recordable as its registry key and constructor arguments (see [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)), and cheap to copy. That makes it a coordinator, not a container of state.
   - Configuration is typed: one constructor argument per setting, named as the algorithm's library names it.
   - A setting, or a combination of settings, that the step can't use raises in the constructor.
   - **Adaptation settings**, such as NUTS's `target_accept`, only configure the step's default adapters. The step lists them in `adaptation_settings`. Each defaults to `None`, which keeps the adapter's own default. A step that sets one can't be combined with an explicit schedule: setup raises, as it does for `tune` and `draws`.
2. `transition` is a pure function of `(state, bundle)`; the one exception is advancing the state's RNG (see [RNG and ownership](#rng-and-ownership)). A population step's `transition` also takes `comm`, its only way to reach the other shards, so its result depends on their states as well, and on nothing else (see [Population steps](#population-steps)).
3. **A step doesn't know whether it is tuning.** It only sees `state.params`. Whether those params are still being adapted is the adapters' business, and whether draws count as warmup is the phase's.
4. **`init` completes a state.** It computes the fields derived from the position and the bundle, such as the log density and its gradient, which `State.new` leaves empty. It is idempotent, so it serves fresh and resumed states alike.
5. The step never touches storage, monitors, processes or other chains. Statistics leave as return values, and the sampler routes them.
6. `stats` declares every statistic with its dtype and shape, so storage can preallocate and monitors know what is available.
7. **A step provides its default adapters, not its default schedule.** `default_adapters` binds adapters to the step's own fields, usually from PyMC's presets (see [Adapters](#adapters)). PyMC puts them in a tuning phase followed by a sampling phase (see [Phases and schedules](#phases-and-schedules)). So every default schedule has the same structure, and the blocks of a compound step always line up. A richer default, such as Stan's windows, is a schedule the user passes.

### Example: random-walk Metropolis

This is everything an author writes for a simple step.

```python
class RWParams(Param):
    scale: ParamField[np.ndarray]             # (ndim,)

class RWSignals(Signal):
    accept_prob: SignalField[float]

@dataclass(frozen=True)
class RWState(StepState[RWParams]):
    logp: float | None = None                 # derived from the position by init()


class RandomWalk(Step[RWState, LogpBundle, RWParams, RWSignals]):
    State, Bundle, Params, Signals = RWState, LogpBundle, RWParams, RWSignals
    stats = {"accepted": Stat(np.bool_),
             "accept_prob": Stat(np.float64, arviz_name="acceptance_rate", monitor="mean")}
    requirements = Requirements(space="any", gradient=False, values="continuous")

    def default_params(self, bundle, init_result):
        approx = init_result.approximation
        return RWParams(scale=np.sqrt(approx.cov.diag()) if approx else np.ones(bundle.space.ndim))

    def default_init(self):
        return SupportPoint(jitter=True)

    def default_adapters(self):
        return (AcceptanceScale(RWParams.scale, accept=RWSignals.accept_prob, target_rate=0.234),)

    def init(self, state, bundle):
        return state.replace(logp=bundle.logp(state.position, state.cond))

    def transition(self, state, bundle):
        noise = state.rng.standard_normal(state.position.shape)
        proposal = state.position + state.params.scale * noise
        logp_new = bundle.logp(proposal, state.cond)
        log_alpha = min(0.0, logp_new - state.logp)
        accepted = np.log(state.rng.uniform()) < log_alpha
        new = state.replace(position=proposal, logp=logp_new) if accepted else state
        new = new.replace(iteration=state.iteration + 1)
        accept_prob = float(np.exp(log_alpha))
        return new, {"accepted": accepted, "accept_prob": accept_prob}, RWSignals(accept_prob)
```

This sketch tunes its scale with `AcceptanceScale`. PyMC's own v7 `Metropolis` (`pymc/step_methods/v7/metropolis.py`) runs legacy `Metropolis`'s algorithm, and its default adapter is `MetropolisTune`, legacy's tuning rule, so the two give the same draws (see [Adapters](#adapters)).

The same step can be tuned differently without touching its code. For example:

```python
schedule = [
    Phase(
        "tune",
        (
            AcceptanceScale(
                RWParams.scale,
                accept=RWSignals.accept_prob,
                target_rate=0.44,
            ),
        ),
        Iterations(500)
    ),
    Phase("sample", (), Iterations(2000), warmup=False),
]
```

### Termination

Termination comes in two kinds, and they live in different places:

- **Intrinsic** termination is part of the algorithm, for example nested sampling reaching its evidence tolerance. The step implements it as `is_finished(state)`. `SMCSampler`'s loop ends the same way, at β = 1 (see [SMC](#smc)).
- **Extrinsic** termination is a budget or a goal: a number of draws, an ESS target, wall-clock time. It is the final phase's `until=` condition (see [Stop conditions](#stop-conditions)).

The loop checks both after every step. Every phase is bounded, so a step with intrinsic termination still gets a bound, a largest number of iterations (see [Stop conditions](#stop-conditions)). If an algorithm has outputs that only exist at the end, such as an evidence estimate, `finalize(state, bundle)` puts them in the chain's final state. The loop saves that state in the chain's last checkpoint (see [The canonical loop](#the-canonical-loop)).

### Compound steps

- `CompoundStep((NUTS(vars=[mu, sigma]), Slice(vars=[k])))` is itself a `Step`.
  - Its state is a tuple of sub-states, one per block, and so are its signals.
  - Its bundle is a tuple of sub-bundles, all built from the same transformed model.
  - Its `transition` is a Gibbs sweep: before each block steps, that block receives the other blocks' current values in `state.cond`.
- Changing `cond` invalidates the log density stored in the block's state, so the compound runs that block's `init` before its `transition`. This is no more expensive than today: legacy step methods recompute the log density at the start of every step.
- External steps, such as a library's kernel wrapped as a `Step`, compose the same way. When blocks use different array libraries, `cond` is converted at block boundaries (zero-copy via DLPack where possible).
- Out of scope for v1: mixing chain steps and population steps in one compound.

**Tuning a compound step.** An adapter is bound to the fields of a step *type*, such as `HMCParams.step_size`. That doesn't say which block it tunes when two blocks share a type. So in a compound's schedule, each adapter is also put on a block:

```python
nuts, rw = pm.NUTS(vars=[mu, sigma]), RandomWalk(vars=[tau])
schedule = [
    Phase("tune", (replace(hmc.step_size, target_accept=0.9).on(nuts),
                   hmc.diag_mass_matrix.on(nuts),
                   AcceptanceScale(RWParams.scale, accept=RWSignals.accept_prob).on(rw)),
          Iterations(1000)),
    Phase("sample", (), Iterations(1000), warmup=False),
]
pm.sample(sampler=pm.StepSampler(step=CompoundStep((nuts, rw)), schedule=schedule))
```

- **A block is named by its step object.** For a compound you didn't build, such as one from `assign_steps`, `step.block_of("mu")` returns the block that samples `mu`. Every variable is in exactly one block, so the lookup is unambiguous.
- **`adapter.on(block)` returns an `OnBlock`**, which checks the binding against the block's type as soon as it is written (see [Adapters](#adapters)). The adapter itself is unchanged, so one preset can go on several blocks.
- **In a compound's schedule, every adapter is on a block.** An adapter on its own only works with a single step.
- **At setup, each block becomes its position.** `check_schedule` checks that every block an `OnBlock` names belongs to the step being sampled. Then the entry is replaced by the block's position in the compound. While sampling, the loop only uses positions: each adapter reads its block's entry of the compound's signals, and its values go into its block's hyperparameters (see [The canonical loop](#the-canonical-loop)). Adapters never see the compound's signals, and the loop never sees step objects.
- **The default schedule merges the blocks' defaults.** A compound's `default_adapters` returns each block's default adapters, put on that block, and its `default_tune` is the largest of its blocks'. Every default schedule is a tuning phase followed by a sampling phase, so the blocks always line up.
- **Adaptation settings are checked in every block.** `CompoundStep((pm.NUTS(target_accept=0.9), rw))` with an explicit schedule raises.
- **Initialization covers every variable.** To run a stage, such as Pathfinder, on some blocks only, wrap it in a `CompoundInit` (see [Compound initialization](#compound-initialization)).

### Population steps

```python
class PopulationStep(Step[PopStateT, BundleT, ParamsT, SignalsT]):
    shardable: ClassVar[bool] = False        # may members be split across workers?

    def groups(self, chains: int) -> tuple[tuple[int, ...], ...]:
        return (tuple(range(chains)),)       # all the run's chains in one group, as DEMetropolis does today

    def transition(self, state: PopStateT, bundle: BundleT, comm: Comm
                   ) -> tuple[PopStateT, Stats, SignalsT]: ...


@dataclass(frozen=True)
class PopulationState(StepState[ParamsT]):   # one shard of a group: the whole group when unsharded
    # position: (members, block size): one row per chain this shard holds
    # params: shared by every member, such as a pooled step size or a temperature ladder; adapters write here
    # rng: the group's stream, the same on every shard, for choices the whole group makes, such as partners
    # iteration: the group's; its members always move together
    members: tuple[int, ...]                       # the chains this shard holds, in member order
    member_rngs: tuple[np.random.Generator, ...]   # one stream per member, so a move doesn't depend on the sharding

    @classmethod
    def new(cls, position, params, rng, members, member_rngs) -> Self: ...
    def shard(self, rank: int, size: int) -> Self: ...   # the members one of `size` shards holds
    @classmethod
    def join(cls, shards: Sequence[Self]) -> Self: ...   # the whole group again, e.g. to resume on other workers
```

- **A population step differs from a chain step in two ways.** Its `transition` takes `comm`, which gives access to collective operations over the whole group (see [Cross-chain communication](#cross-chain-communication)); unsharded on one worker, it receives an identity `comm`. And it forms its groups from the run's chains (`groups`; see [Groups, scheduling and failure](#groups-scheduling-and-failure)).
- **Every member is one of the run's chains**, as in DE-MC, stretch moves and parallel tempering. Each member records one draw per iteration, as any chain does. SMC's particles aren't chains, so SMC has a sampler of its own instead (see [SMC](#smc)).
- **Its state is a `StepState`**, so the loop, the adapters, the control points and the codec treat it like any other. Subclasses add per-member fields with the same leading axis, such as the members' log densities.
- **Each member keeps its own RNG**, and choices the whole group makes come from the group's RNG, which every shard advances identically. So the draws don't depend on how the group is split across workers, up to the open question on the order of reductions (see [How `comm` works](#how-comm-works)).

### Continuous adaptation: GHMC, MEADS and adaptive Metropolis

The previous draft required the final phase to have no adapters. That rule is too strict. Three different things get called "continuous adaptation", and the framework puts each one in a different place.

| Kind | Example | Where it lives | Why the draws are valid |
|---|---|---|---|
| **Part of the Markov state** | GHMC's partially refreshed momentum, $p \leftarrow \alpha p + \sqrt{1-\alpha^2}\,\xi$ (Horowitz, 1991) | `GHMCState.momentum`; the damping α in `Params` | The kernel is fixed on the extended space $(x, p)$ and leaves $\pi(x)\,\mathcal{N}(p)$ invariant |
| **Ensemble kernel** | MEADS (Hoffman & Sountsov, 2022): each fold's step size, damping and preconditioner come from the *other* folds' current states. Also stretch moves. | A `PopulationStep`; the "adapted" quantities are computed inside `transition` | It's a fixed kernel on the product space. Each fold's update conditions only on the other folds, so it leaves $\prod_i \pi(x_i)$ invariant. Updating every fold at once from each other's states would not. |
| **History-dependent adaptation** | Adaptive Metropolis (Haario et al., 2001); covariance estimators whose updates shrink like $1/n$ | An `Adapter` declaring `validity="diminishing"` | Not invariance: ergodicity holds under diminishing adaptation and containment (Roberts & Rosenthal, 2007) |

So yes: GHMC with persistent momentum is a pure step with an ordinary, non-adaptive sampling phase. That isn't a workaround; it is the correct mathematical description. It also means the conformance kit's invariance check applies to GHMC directly: start from exact draws of $\pi(x)\,\mathcal{N}(p)$.

The old rule becomes this one: **every adapter active in a phase with `warmup=False` must declare a `validity` other than `"warmup_only"`.** The schedule validator rejects any other adapter unless the phase opts out explicitly, and the opt-out is recorded in the output's attributes.

## Step state

```python
@dataclass(frozen=True)
class StepState(Generic[ParamsT]):
    position: np.ndarray                    # this step's block, raveled, in bundle.space
    params: ParamsT                         # tunable parameters; adapters write here
    rng: np.random.Generator                # one independent stream per chain
    iteration: int = 0
    cond: RaveledVars | None = None         # other blocks' values, inside a compound
    bundle_fingerprint: str | None = None   # which bundle the derived fields were computed with

    @classmethod
    def new(cls, position, params, rng) -> Self: ...
    def replace(self, **changes) -> Self: ...
    def snapshot(self) -> Self: ...         # independent copy, including the RNG's bit-generator state


class HMCParams(Param):                     # see "Parameters and signals"
    step_size: ParamField[float]
    inverse_mass_matrix: ParamField[Covariance]


@dataclass(frozen=True)
class NUTSState(StepState[HMCParams]):
    logp: float | None = None               # derived from the position: None until init()
    grad: np.ndarray | None = None
```

Authors subclass `StepState` and add fields. Anything that changes from one step to the next belongs here and nowhere else.

Fields such as `logp` and `grad` are derived from the position. Storing them saves the next transition from recomputing them. `State.new` leaves them empty, and `step.init` computes them; it computes them again on resume, for the rebuilt bundle.

### RNG and ownership

**What we do today, and keep.**

- `pymc.sample` spawns one `Generator` per chain from the user's seed: `get_random_generator(random_seed).spawn(chains)` in `pymc/sampling/mcmc.py:921`.
- Each worker rebuilds its generator from a `RandomGeneratorState`, because pickling a `Generator` loses its `SeedSequence` (numpy#27727; `pymc/sampling/parallel.py:157-160`).
- The worker then hands the generator to the step method in `setup_chain`.

Independent streams per chain plus one process per chain already give correct parallel sampling, and v1 keeps exactly that. The only change is where the generator lives: it moves from the step method into the state.

**The remaining issue is purity, not threads.** `transition` advances the generator in place, so the state it was given is modified. That is harmless in a worker process, as long as nothing else holds a reference to the old state. Instead of requiring counter-based keys now, the contract states a **linear ownership** rule:

- `transition` and `init` consume the state they are given. The caller must not use that object again.
- Anything that needs to keep a state calls `state.snapshot()` first: checkpoints, consistent cuts, and the conformance kit's purity check.
- In the normal loop this costs nothing.

**Leaving room for later.** Counter-based keys (Philox key + counter, as in JAX) can come later, and are only needed if the loop is lowered to JAX. To make that change non-breaking, everything except the step's own `transition` treats `state.rng` as opaque.

**Hidden RNGs.** Compiled graphs can contain shared random-generator variables with default updates. A step's `init` reseeds the ones in its bundle from the state's generator, as `reseed_rngs` does today. The initial-point function, whose jitter uses them, belongs to initialization and is reseeded from each chain's seed (see [Initialization](#initialization)). No randomness may come from anywhere else.

### Serialization, checkpoints and resume

**Nothing that storage keeps is pickled.** Pickle is only used between the calling process and its own workers, to send them the spec, the bundle and the writers, and never touches a file. The one exception is `LegacyStep`, below. Everything storage keeps is an `Encoded` record, made of arrays plus JSON:

```python
@dataclass(frozen=True)
class Encoded:                                   # what storage writes natively: a zarr group, a DataTree node
    arrays: Mapping[str, np.ndarray]             # by path, e.g. "state/params/inverse_mass_matrix/diag"
    attrs: Mapping[str, JSONValue]               # types, arguments and scalars; an array appears as its path
```

There are two kinds of records:

- **The run record**, which `storage.begin` writes once: the sampler's name, the bundle's fingerprint, and the spec as the sampler encodes it (`Sampler.record`). For a step sampler, that covers the description, the step, the schedule, the seeds, the initialization result and each chain's starting state.
- **Each chain's checkpoints**, encoded by the sampler's `checkpoint_codec` (see [The sampler contract](#the-sampler-contract)). Every checkpoint extends `ChainCheckpoint`, so its position in the schedule and its boundary are known whatever its format. For a step sampler, a checkpoint is the chain's `ControlPoint`, which adds its step state and its adapter states.

A resume needs four things: the step states, the position in the schedule (phase index and progress within the phase), the adapter states, and the `InitResult`, which adapters still read when a later phase starts. The `InitResult` is in the run record, and the rest is in each chain's checkpoint. Without the adapter states, a run stopped during warmup couldn't resume.

**How objects are recorded.**

- **A state is recorded field by field.**
  - State and adapter-state fields must be arrays, scalars, strings, `None`, or nested frozen dataclasses of those, such as the `Covariance` types.
  - A nested dataclass is recorded with its registry key, so the right subclass comes back, for example `DiagCov` or `DenseCov`.
  - The RNG is recorded as its bit generator's state and its seed sequence, which is what `RandomGeneratorState` already sends to workers.
- **A component is recorded as its registry key plus its constructor arguments as JSON.** Components are steps, adapters, stop conditions, and references to parameter and signal fields.
  - Configuration is typed constructor arguments (see [The contract](#the-contract)), so the arguments rebuild the same object.
  - Model variables, such as a step's `vars`, are recorded by name and found again in the model passed to `resume`.
  - Arrays among the arguments go in `arrays`. A compound step records its blocks as nested components.
- **Setup checks that everything can be recorded** (`check_recordable`), from the `State` class's annotations and the components' arguments, as `check_schedule` checks bindings. A state that can't be recorded fails before anything is compiled, not at the first checkpoint.
- **There is no pickle fallback.** A step whose state holds another type registers an encoder for that type.

**The registry.** There is one registry for every recordable class: steps, states, adapters, stop conditions, covariances and the rest. Every class in a record is looked up in it, and it never imports a module that a record names. In this order:

1. **Classes already defined in this process.**
   - PyMC's own classes register when PyMC is imported.
   - Every subclass of a PyMC base class (`Step`, `StepState`, `Param`, `Adapter`, `StopCondition`, `Covariance`, …) registers when its class statement runs.
   - Any other dataclass used in a state registers with the `@pymc.recordable` decorator.
2. **A `pymc.steps` or `pymc.adapters` entry point of that name**, resolved under the same rules as samplers (see [Security](#security-protecting-entry-points-from-hijacking)). Loading it imports the plugin's package, which registers the plugin's other classes. So a package that provides adapters but no steps declares them in `pymc.adapters`.
3. **Otherwise, resume raises**, naming the class and asking the user to import the module that defines it.

- **A class's registry key is `(module, name)`**, where `name` is the class's `registry_name`, if it declares one, and its `__qualname__` otherwise. So classes from different modules never clash.
  - A plugin's step or adapter declares the name of its entry point as its `registry_name`.
  - A class defined in a notebook is `("__main__", "MyStep")`, so a run can be resumed from another notebook once that notebook defines the class too.
- **A lookup checks the kind.** A record always knows what kind of component each position holds, a step, a state or an adapter, so it looks each class up with that kind (`lookup(module, name, base=Step)`). A class of another kind under that key raises.
- **Re-defining a class replaces its entry.** So re-running a notebook cell, reloading a module, or defining a class inside a function all work. Only keys whose module is `pymc` or under it can't be replaced: registering another class under one of them raises.
- **Modules that PyMC moves keep decoding.** An alias table maps a module's old path to its new one, so records written under `pymc.step_methods.v7.*` still decode after the switch-over moves the v7 modules up (see [Concrete plan and internal milestones](#concrete-plan-and-internal-milestones)).
- **Short names that users type, such as `sampler="nutpie"`, are a separate mechanism:** one entry-point group per kind (`pymc.samplers`, `pymc.steps`, `pymc.adapters`), under the rules in [Entry points](#entry-points-plugging-in-without-changing-pymc).

**Every storage persists checkpoints.** This is part of the `Storage` contract, not a feature of some backends (see [Storage](#storage)).

- Durable storage, such as zarr, writes them as the run goes, so a run can be resumed after a crash, from its last checkpoint. The `_sampling_state` group of `ZarrTrace` already exists for this.
- In-memory storage keeps each chain's latest checkpoint and the run record as arrays and attributes, in a group of the returned `DataTree`. So they survive `to_netcdf` and `to_zarr`, and a stopped run can be resumed from its result, including after the result has been saved to disk.

**Resuming.**

- **Resuming means loading the records and discarding any draws stored after each chain's checkpoint.** The sampler then rebuilds a fresh bundle, and a step sampler calls `init` on each state. Initialization doesn't run again. Because the RNG is part of the state, the resumed draws are the ones an uninterrupted run would have produced.
- **The bundle fingerprint detects a changed model or changed data.** It is in the run record and in each state. If it changed, resume fails, unless the user explicitly accepts the change. The fingerprint is compared only when resuming, never during a run.
- **Population steps.** Each shard's checkpoint holds its `PopulationState`, and a group's shards are captured at a consistent cut (see [Consistent cuts](#consistent-cuts)). SMC's checkpoint holds its whole population (see [SMC](#smc)).
- **Resuming runs no code from the file.** Records hold only arrays and JSON, and classes come only from the registry. A sampler with its own format, such as opaque bytes, is as safe as its library's decoder.

**`LegacyStep` is the exception.** A legacy step object holds compiled functions and keeps no record of its constructor arguments, so it can only be pickled. `LegacyStep` records it, and its checkpoints, with pickle, under its own format, `pymc-legacy-pickle/1`. Resuming such a run unpickles, so it needs an explicit opt-in on the storage, such as `ZarrStorage(path, allow_pickle=True)`. Without the opt-in, resume raises. Each legacy step leaves this path when it is ported.

## Compiled bundles

### What a bundle is

```python
class CompiledBundle(ABC):
    space: ModelSpace                     # what the callables operate on
    fingerprint: str                      # hash of the graph, the model transform and the data

    @property
    def functions(self) -> Mapping[str, Callable]: ...   # every compiled callable, by field name

    @classmethod
    @abstractmethod
    def build(cls, model: Model, vars: Sequence[Variable] | None = None, *,
              transform: Callable[[Model], Model] | None = None,
              compile_kwargs: dict | None = None) -> Self: ...

    @abstractmethod
    def postprocess(self, raw: RawDraws) -> DrawBatch: ...    # unravel, untransform, deterministics
    @abstractmethod
    def output_layout(self) -> OutputLayout: ...              # what postprocess produces: names, shapes, dims
    def clone(self) -> Self: ...          # for threads; added later (see Threads: not supported in v1)


@dataclass(frozen=True)
class OutputLayout:                       # what postprocess produces; storage allocates from it
    vars: Mapping[str, VarLayout]         # each recorded variable's shape, dtype and dims
    coords: Mapping[str, np.ndarray]
    dims: Mapping[str, tuple[str, ...]]   # the dims of every named variable, data included
    data: Mapping[str, Mapping[str, np.ndarray]]   # groups that don't change during a run,
                                          # such as "observed_data" and "constant_data"
```

Concrete bundles are typed dataclasses. The fields document exactly which callables exist and with what signature, and `.functions` exposes them as a mapping for generic code. Its default lists the fields that hold a callable. A bundle that isn't a dataclass overrides it.

`CompiledBundle` isn't a dataclass, so a dataclass bundle doesn't inherit `space` and `fingerprint` as fields: it declares them itself, as `PyMCBundle` does below.

**PyMC's bundles** are in `pymc.bundles.model`:

```python
class PyMCBundle(CompiledBundle):          # abstract; each subclass becomes a frozen dataclass
    builders: ClassVar[Mapping[str, Builder]] = {}   # how to build each field the class introduces
    space: ModelSpace
    fingerprint: str
    point_fn: PointFunction                # the model's trace point function, for postprocess
    layout: OutputLayout

    @classmethod
    def build(cls, model, vars=None, *, transform=None, compile_kwargs=None) -> Self:
        return ModelBundleCache(model, transform=transform, compile_kwargs=compile_kwargs).get(cls, vars)


class LogpBundle(PyMCBundle):
    builders = {"logp": build_logp}
    logp: Callable[[np.ndarray, RaveledVars | None], float]


class GradBundle(PyMCBundle):
    builders = {"logp_dlogp": build_logp_dlogp}   # after rewrite_pregrad, as Model.dlogp does
    logp_dlogp: Callable[[np.ndarray, RaveledVars | None], tuple[float, np.ndarray]]


class PriorLikelihoodBundle(PyMCBundle):
    builders = {"prior_loglik": build_prior_loglik}
    prior_loglik: Callable[[np.ndarray, RaveledVars | None], tuple[float, float]]   # varlogp, datalogp


class ModelBundle(PyMCBundle):             # no callables; used in the calling process only
    builders = {"model": ..., "compile_kwargs": ...}
    model: Model                           # after model_transform
    compile_kwargs: Mapping[str, Any]


class GradPriorLikelihoodBundle(GradBundle, PriorLikelihoodBundle):   # both callables; no body
    pass


class TemperedBundle(PyMCBundle):          # SMCSampler's, batched over particles; M6
    prior_logp_batch: Callable[[np.ndarray], np.ndarray]
    loglik_batch: Callable[[np.ndarray], np.ndarray]
```

- **`PyMCBundle` is abstract.** It holds what every PyMC bundle has: the space, the fingerprint, the postprocessing, and the shared `build`. A subclass only declares its callables, as fields.
- **`LogpBundle`** has the model's log density, for gradient-free steps. **`GradBundle`** has the log density and its gradient as one function, `logp_dlogp`, which applies `rewrite_pregrad` before differentiating, as `Model.dlogp` does. **`PriorLikelihoodBundle`** has `prior_loglik`, which gives `model.varlogp` and `model.datalogp`, split as SMC splits them today. **`ModelBundle`** holds the transformed model and the compile options, and no callables, for initialization stages that compile their own graphs. It holds the model, so it can only be used in the calling process.
- **Bundles combine by plain inheritance, with no body.** `GradPriorLikelihoodBundle` above has both `logp_dlogp` and `prior_loglik`, and is an instance of both its bases. Each class that introduces a field says how to build it in its `builders` mapping, and the mappings are merged along the MRO.
- **One `ModelBundleCache` per run builds every bundle of the run** (see [How stages reach the model](#how-stages-reach-the-model)). It builds each graph once, and memoizes compiled functions by field and variables, whichever bundle holds them. So a function compiled for the step is reused by an initialization stage: the `logp` that `SupportPoint(jitter=True)` checks its points with is the one a Metropolis step's `LogpBundle` holds.
- **`cond` is an explicit second raveled input**, never a shared variable (see [Rules for the callables' arguments](#rules-for-the-callables-arguments)).
- **The batched bundle that `SMCSampler` needs**, `TemperedBundle`, comes in M6.

Most step authors reuse PyMC's bundles. A new bundle type is only needed when a step requires a callable that none of the existing ones provide.

### The space a bundle works in

The bundle records which space its callables operate in, so steps never have to inspect the model to find out whether it was transformed.

```python
@dataclass(frozen=True)
class VarSpace:
    name: str
    shape: tuple[int, ...]          # in the bundle's space, i.e. after the transform
    dtype: np.dtype
    start: int                      # its offset in the flat position vector
    transform: str | None           # the transform's name, e.g. "log"; None → sampled on the original scale
    constrained: bool               # bounded support with no transform applied
    discrete: bool
    ndim_supp: int = 0              # the dimensions of one draw of its distribution: 0 for a scalar one

    @property
    def size(self) -> int: ...
    @property
    def slice(self) -> slice: ...   # where it is in the flat position vector

@dataclass(frozen=True)
class ModelSpace:
    vars: tuple[VarSpace, ...]      # the step's block, in ravel order, laid out contiguously
    jacobian: bool                  # whether logp includes the transforms' log-Jacobian

    @property
    def ndim(self) -> int: ...      # the length of the flat position vector
    def ravel(self, point: Mapping[str, np.ndarray]) -> np.ndarray: ...   # a point by name → the flat position
    def unravel(self, x: np.ndarray) -> dict[str, np.ndarray]: ...       # the flat position → a point by name
    def point_map_info(self) -> tuple[...]: ...   # the layout as RaveledVars.point_map_info
```

- **A space holds plain values only**, because it is recorded, compared and sent to workers. The transform is named, not held.
- **Each variable records its offset**, so the space is the ravel layout itself: `var.slice` finds a variable in the flat vector, `ravel` and `unravel` convert between a point by name and the flat position, and `point_map_info()` gives `DictToArrayBijection` the same layout. `ModelSpace` checks that the offsets are contiguous.
- **`ndim_supp` is the dimensions of one draw of the variable's distribution**, as its `RandomVariable` declares them. Metropolis uses it to choose between joint and elementwise updates, as legacy `Metropolis` does.

What this enables:

- `check_space(step.requirements, bundle.space)`, from `pymc.step_methods.base`, runs at setup, and raises a `SpaceMismatchError` that names the variables at fault. For example, `model_transform=remove_value_transforms` combined with NUTS fails immediately with "`sigma` has bounded support and no transform; NUTS requires an unconstrained space", instead of producing divergences halfway through the run.
- `postprocess` and `RawDraws.space` use it to map draws back to the original scale, so the output looks the same whichever step or sampler produced it.
- A compound step checks that all its blocks were built from the same transformed model.

### Built once, in the calling process

- `build` runs in the calling process. It applies `model_transform` first, so static changes to the model happen once, before any worker starts. Examples: `remove_value_transforms`, `do`, `observe`, freezing data, reparameterizations.
- The PyTensor backend (C, numba, JAX) is chosen at this point, through `pymc.sample`'s `backend=` or `compile_kwargs`. The translation folds `backend` into `compile_kwargs["mode"]`, through `resolve_backend_compile_kwargs`, which raises when both are given, so bundles only receive `compile_kwargs`. PyMC's steps don't take a `backend` argument.
- Each bundle is pickled once per worker. Unpickling rebuilds the compiled functions, at a cost that depends on the backend:
  - C loads from its compile cache, which is cheap.
  - numba may re-JIT unless its cache is warm.
  - JAX re-traces on the first call.
  - With the `fork` start method, workers inherit the compiled functions and pay nothing.
- PyMC already works this way today: step methods that hold compiled functions are pickled to each worker (`_Process._unpickle_step_method`).

### Rules for the callables' arguments

1. Every per-call input is an explicit argument: the position, other blocks' values (`cond`), β, a batch of particles. This replaces how `ArrayStepShared` conditions on other blocks today, through `shared[var].set_value(...)`, which is hidden mutable state.
2. In PyMC's bundles, model data is fixed for the lifetime of the bundle. Changing data means building a new bundle; the fingerprint changes, and `init` recomputes the derived fields. This is a property of PyMC's bundles, not a requirement of the contract; see the next section.
3. Randomness enters only through the state's RNG.
4. Callables never cross a process boundary on every step. The bundle travels once; states travel at the start and at checkpoints; each step sends only small records.

### Models that change during a run

No step or sampler that PyMC ships changes the model while it samples. Trans-dimensional samplers (reversible jump, birth–death), samplers that add or remove mixture components, and samplers that rewrite the model as they learn about it are not planned. **The contracts must not rule them out**, though, so that someone else can build one without fighting the framework.

Such a step stays stateless, as follows:

- **The bundle may hold the `pymc.Model` itself** and compile from it on demand, keeping compiled functions in a cache keyed by the model's current structure.
- **What changes goes in the state**: which components exist, the current dimension. It reaches the bundle's callables as an explicit argument, just as `cond` and β do.
- The state remains the only thing that evolves. Memoized compilation inside the bundle can't be observed from outside it, so `transition` is still a pure function of `(state, bundle)`.

The contracts promise the following, so that such an extension keeps working:

- **Samplers treat a bundle as opaque**, apart from `space`, `fingerprint`, `postprocess`, `clone` and pickling. They never assume that `functions` is fixed, or that it was compiled before the run started.
- **The fingerprint identifies the bundle's starting model**, and is compared only on resume.
- **Shapes may vary.** A state's `position` has no fixed length in the contract; `ModelSpace` describes the starting point; `Stat` shapes can have `None` dimensions.
- **The step reports the current structure** with `structure(state)`: a hashable key, such as the number of components, or `None` for a model whose structure never changes. A batch of draws never spans two structures and carries its key, so `postprocess` picks the compiled functions for that structure, and storage sees when shapes change (see [The common output format](#the-common-output-format)).
- **A storage that can't store varying shapes raises** (`StorageCapabilities.variable_shapes`), instead of truncating or padding.

### Threads: not supported in v1

PyTensor `Function`s aren't reentrant. Each one owns its input and output storage and the containers of the shared variables it updates, RNGs included. Two threads calling the same function overwrite each other's values.

Processes avoid the problem, because each worker unpickles its own copy. So the v1 position is: **parallelism is process-based, and thread-based samplers aren't supported yet.**

The contract will include `clone()`, which gives a caller its own copy of a bundle for each thread. It is samplers that decide when to clone, not step authors.

- **`Function.copy()` alone isn't enough.** A copy gets its own input and output storage, but it still shares the shared variables that the function updates. So two clones would still advance each other's RNGs.
- **So the default copies each function with `copy(swap=...)`.** The swap replaces each shared variable the function updates with a new one that holds a copy of its value. `SharedVariable.clone()` doesn't work for this, because the clone keeps the same container.
- **`clone()` is added together with the first code that calls a bundle from several threads.** That is the conformance kit's sharded `comm` (see [How it is generic](#how-it-is-generic)), unless a thread-based sampler comes first. Adding a method with a default then doesn't break any bundle written before it. So a thread-based sampler, useful with free-threaded Python, can be added later without changing any step or bundle.

## Initialization

Initialization runs in the calling process, after the bundles are built and before any step state exists. It is a pipeline of stages:

1. A **root** stage gives the model's support point.
2. Each **later stage** starts from what the previous one returned and refines it: MAP, ADVI, Pathfinder, jitter.
3. Each chain's starting position is **drawn** from what the last stage returned.

```python
@dataclass(frozen=True)
class Approximation:                       # Gaussian, in bundle.space
    mean: np.ndarray
    cov: Covariance                        # DiagCov, DenseCov or LowRankPlusDiag; see "Parameters and signals"
    vars: tuple[str, ...] | None = None    # the variables it covers; None: all. Fewer after a CompoundInit


class InitialDistribution(ABC):            # what a stage returns, and the next stage starts from
    space: ModelSpace
    approximation: Approximation | None    # a Gaussian summary, when the stage has one

    @abstractmethod
    def draw(self, seeds: Sequence[int]) -> np.ndarray: ...    # one point per seed: (len(seeds), ndim)


class InitStrategy(ABC):                   # one stage, or a pipeline of them
    Bundle: ClassVar[type[CompiledBundle]] # the bundle a single stage uses; a pipeline has none

    # A single stage overrides these with class attributes (root = True); a pipeline derives them
    @property
    def root(self) -> bool: ...                     # starts from the model alone: SupportPoint, PriorDraw
    @property
    def provides_approximation(self) -> bool: ...   # ADVI, Pathfinder, Laplace
    @property
    def forwards_approximation(self) -> bool: ...   # passes its upstream's approximation on: Jitter

    @abstractmethod
    def __call__(self,
        bundles: BundleCache,                  # it asks for its own bundle: bundles.get(self.Bundle)
        upstream: InitialDistribution | None,  # None only for a root
        seed: int,
    ) -> InitialDistribution: ...

    def __rshift__(self, other: "InitStrategy") -> "InitPipeline": ...


@dataclass(frozen=True)
class InitPipeline(InitStrategy):          # stage >> stage >> ...; itself a stage
    stages: tuple[InitStrategy, ...]       # flattened; only stages[0] may be a root


@dataclass(frozen=True)
class InitResult:                          # what the step and the adapters receive
    positions: np.ndarray                  # (chains, ndim), in bundle.space; (chains, particles, ndim) for SMC
    approximation: Approximation | None = None


class ModelBundle(PyMCBundle):             # for stages that compile their own graphs (see "What a bundle is")
    model: Model                           # after model_transform
    compile_kwargs: Mapping[str, Any]
```

### The root: today's initial point

- `SupportPoint(initvals=None, jitter=False, max_retries=10)`, in `pymc/initial_point/root.py`, is today's initial point: each variable's support point or its `initval`, overridden by `initvals`, in the step's space.
  - With `jitter=True`, it adds today's uniform jitter inside the compiled graph, and redraws a point whose log density isn't finite, up to `max_retries` times. This is `_init_jitter` unchanged, so it reproduces today's starting points.
  - `initvals` can be one dict or one per chain, as today. With one per chain, the i-th point drawn uses the i-th chain's values, and drawing more points than there are chains raises.
- `PriorDraw()` draws from the prior instead, in the step's space. `SMCSampler` starts from it, with a population per chain, and raises at setup for any other pipeline, because tempering assumes the particles come from the prior. `PriorDraw()` itself raises at setup for a model whose prior can't be drawn from, for example one with a `Flat` variable.
- Both compile from the model, because `initvals` and per-variable choices such as `initval="prior"` change the graph. Their `Bundle` is `ModelBundle`. With `jitter=True`, `SupportPoint` also takes a `LogpBundle` from the run's cache, to check each point, so it shares the compiled log density with a step that uses one.
- **`with_root(init, *, chains)` puts `SupportPoint()` first** when the pipeline has no root. Every sampler's setup calls it, and it also checks initial values given per chain against the number of chains, so a mismatch raises before anything compiles.
- **Initial values are only ever a root's setting.** No sampler has an `initvals` setting of its own. The deprecated `pymc.sample(initvals=...)` puts them on the root of the initialization that the call would have used, as part of M4's translation (see [What happens to each existing argument](#what-happens-to-each-existing-argument)).

### Later stages

- Each one receives the previous stage's `InitialDistribution`, and draws as many starting points from it as it needs: one for MAP and ADVI, one per path for Pathfinder.
- It returns a new distribution: a point mass at the mode for MAP, a Gaussian for ADVI, the importance-resampled draws for Pathfinder.
- That is why stages pass distributions and not an array with one position per chain: how many points a stage needs has nothing to do with the number of chains.
- `Jitter(scale, max_retries)` adds uniform noise in numpy to the draws of the stage before it, and redraws a point whose log density isn't finite. Its `Bundle` is `LogpBundle`, and it passes the approximation on, as in `Pathfinder(num_paths=4) >> Jitter(0.1)`. To reproduce today's draws, jitter the root instead (`SupportPoint(jitter=True)`).
- The other stages are `MAP()`, `ADVI(n)`, `Pathfinder(num_paths)`, or a short run of another step.

### Compound initialization

**Every stage covers every free variable**, so `>>` composes any stages. A stage that can't handle one of the variables, such as Pathfinder with a discrete variable, raises at setup. Today's ADVI and MAP inits only run when NUTS samples every variable.

**`CompoundInit` runs separate pipelines on separate sets of variables.** It is itself a later stage, so it composes with `>>` like any other:

```python
nuts, mh = pm.NUTS(vars=[mu, sigma]), pm.Metropolis(vars=[k])
init = SupportPoint(jitter=True) >> CompoundInit({(mu, sigma): Pathfinder(num_paths=4)})
pm.sample(sampler=pm.StepSampler(step=CompoundStep((nuts, mh)), init=init))
```

- **The sets share one root**, which comes first in the pipeline. So the root's initial values apply to every set, and each set's pipeline has no root of its own.
- **Each set's pipeline refines only its variables.** While it runs, the other variables stay at the root's point, as a compound block's do through `cond`. Its stages receive a cache over its variables only (`bundles.restrict(vars)`), so their bundles are built for those variables, and each stage's requirements are checked against them. Variables in no set keep the root's values.
- **The sets must be disjoint.** A set can also be named by a block of a compound step, as with adapters: `CompoundInit({nuts: Pathfinder()})` covers the variables `nuts` samples.
- **It returns one distribution over every variable**, in the step's space, so later stages and the final draw work as usual: `... >> CompoundInit(...) >> Jitter(0.1)`.
- **It provides an approximation for the variables whose pipeline provides one**, and its `Approximation.vars` lists them. `check_schedule` checks an adapter that needs one against its block's variables: `WindowedDiag(from_approx=True).on(nuts)` needs the set that covers `nuts`'s variables to provide an approximation.
- **A compound step gives each block its slice of the `InitResult`**, in `default_params` and to that block's adapters: the positions of its variables, and the approximation restricted to them, or `None` if it doesn't cover them.
- **A compound step's `default_init`** is one root for all its blocks, `SupportPoint(jitter=True)` as today, followed by a `CompoundInit` of the later stages in its blocks' defaults, if any have one.

### How stages reach the model

- A stage declares its `Bundle`, as a step does. Every bundle, the step's and each stage's, is built from the same transformed model, through one build cache: PyMC's is `ModelBundleCache` (see [What a bundle is](#what-a-bundle-is)). A callable that several bundles need, such as the log density and gradient that both NUTS and Pathfinder use, compiles once.
- **A stage receives the cache, not a bundle**, and asks it for its own: `bundles.get(self.Bundle)`. So a stage that runs other stages, such as `CompoundInit`, can hand each of them a cache over fewer variables.

  ```python
  class BundleCache(ABC):                    # one per run, in the calling process only
      model: Model                           # after model_transform
      compile_kwargs: Mapping[str, Any]      # backend= already folded in
      vars: tuple[Variable, ...] | None      # the variables it covers; None: every free variable

      def get(self, Bundle: type[BundleT], vars=None) -> BundleT: ...   # built on the first request; None: its vars
      def restrict(self, vars) -> "BundleCache": ...                    # fewer variables, sharing the bundles
  ```

  `get` and `restrict` raise for a variable the cache doesn't cover.
- So what a stage returns is always in the space the step samples in. A stage holding the untransformed model couldn't guarantee that: under a `model_transform` that marginalizes a variable, it would still optimize that variable.
- A stage that needs the model itself declares `ModelBundle`. A native Pathfinder declares a bundle with `logp_dlogp` and a batched log density. A wrapper around the current pymc-extras implementation, which takes a model, can declare `ModelBundle` until it is ported.
- Initialization runs in the calling process, so the stages' bundles never travel to workers.

### Results stay out of the bundles

The bundles are a function of the model, the transform and the backend, while initialization results depend on the seed. Keeping the two apart keeps the fingerprint stable for resume, lets a bundle be reused for another run of the same model, and keeps per-chain data out of what is sent to workers. The `InitResult` belongs to the run, and the run record saves it (see [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)).

What initialization learns can still shape the run, in two ways that don't involve the bundles:

- **If it should change what is compiled**, for example choosing between a centered and a non-centered parametrization from a quick fit, it is a `model_transform` that happens to run inference, and it runs before any bundle is built.
- **If it should change how the step moves**, for example whitening with the approximation's covariance, it goes into the step's parameters, such as NUTS's inverse mass matrix, and nothing is recompiled.

### Drawing the starting positions

- The last stage's distribution is drawn once, in the calling process, with one seed per chain, and the workers receive the positions. Drawing them all together matters:
  - adaptation can need every chain's start: today, `adapt_diag` starts its running estimate from their mean (`pymc/sampling/mcmc.py:1893`);
  - Pathfinder's resampling should draw without replacement across chains;
  - a distribution can hold compiled functions or JAX state, which no worker needs.
- **Seeds:** initialization only uses the integer seeds derived from the chains' generators (see [Body](#body)). The final draw gives chain i the i-th seed. The pipeline runs once for all chains, with the first chain's seed, and every stage in it gets a seed of its own:
  - the last stage gets the pipeline's seed;
  - each earlier stage gets a seed derived from the one after it, by `upstream_seed(seed)`.

  Pipelines are flattened, so no two stages share a seed, and `a >> (b >> c)` seeds its stages as `(a >> b) >> c` does. A stage that runs other stages, such as `CompoundInit`, derives their seeds from its own in the same way, and a stage that needs several streams spawns them from its own seed.

  The last stage keeps the first chain's seed because that is what today's `init` strings do with their one random stage: `"advi"` and `"advi_map"` fit ADVI with it, and `"jitter+map"` jitters MAP's start with it. The stages before it in their translations, `SupportPoint()` and `MAP()`, use no randomness. So each translated stage runs with the seed it runs with today.
- The seeds are integers, not generators, because today's initial-point function is reseeded from an integer (`reseed_rngs`), and that is what reproduces today's draws.

### Hand-off to adaptation

- The `InitResult` is what `step.default_params(bundle, init_result)` and `adapter.init(current, init_result)` read. Some adapters use the positions: today's `"jitter+adapt_diag"` starts its running estimate from their mean. Others use the approximation: today's `"advi+adapt_diag"` becomes `SupportPoint() >> ADVI()` plus `WindowedDiag(from_approx=True)`.
- **Declared output:** each stage declares whether it provides an approximation of the posterior or only starting positions. A pipeline provides one if a stage does and every stage after it either provides its own or passes it on, as `Jitter` does (`forwards_approximation`). `check_schedule` uses the declaration: an adapter that needs the approximation is rejected at setup when initialization can't provide one. For example, `init=SupportPoint(jitter=True)` with `WindowedDiag(from_approx=True)` fails with "SupportPoint provides starting points only; WindowedDiag(from_approx=True) needs an approximation, for example from ADVI(), Pathfinder() or MAP()". This follows the `returns_posterior` flag of Jesse Grabowski's [inference-configuration sketch](https://gist.github.com/jessegrabowski/9918bb7b4cd7cc6243a39183b826b71f).

## Adaptation and schedules

### How tuning is organized

A step has several hyperparameters: NUTS has a step size and an inverse mass matrix, random-walk Metropolis a proposal scale. During warmup, tuning sets some of them from the chain's own draws.

- **One adapter per tuned hyperparameter.** Each tuned hyperparameter is handled by its own `Adapter` object. After every iteration, the adapter reads what the step reported about that iteration (its *signals*, such as the acceptance statistic), updates its estimate, and gives the hyperparameter a new value.
- **Adapters that run together form a `Phase`.** A phase is a stretch of iterations that lasts until its stop condition holds, and its adapters are applied after every iteration of that stretch. A phase without adapters keeps every hyperparameter fixed.
- **A sequence of phases is a `Schedule`.** Tuning can take several phases, as in Stan's windows, or a diagonal estimate followed by a dense one. The last phase of a run usually has no adapters, and holds the draws that are kept.

Today's default NUTS run, in these terms:

```python
schedule = [
    Phase(
        "tune",
        (
            DualAveraging(
                HMCParams.step_size,
                accept=HMCSignals.accept_stat,
                target_accept=0.8,
            ),
            WindowedDiag(
                HMCParams.inverse_mass_matrix, draws=HMCSignals.position
            ),
        ),
        until=Iterations(1000),
    ),
    Phase("sample", (), until=Iterations(1000), warmup=False),
]
```

1. Before the first tuning iteration, each adapter starts from its hyperparameter's initial value, set by `step.default_params`, and from the initialization result.
2. In each tuning iteration, the step moves the chain and reports its signals. Each adapter reads the signals it is bound to, updates its estimate, and proposes a new value for its hyperparameter. The next iteration uses the new values.
3. When the phase ends, each adapter hands over a final value. Dual averaging, for example, explores with a noisy step size and hands over a smoothed average.
4. The sampling phase has no adapters, so the hyperparameters stay fixed, and its draws are kept.

The step never knows whether it is being tuned: it only reads its hyperparameters from its state. The rest of this section describes each piece in turn.

### Parameters and signals

A step is coupled to adaptation through exactly two declarations: what it lets adapters tune (`Params`) and what it reports to them after each iteration (`Signals`).

```python
class HMCParams(Param):                            # tunable
    step_size: ParamField[float]
    inverse_mass_matrix: ParamField[Covariance]    # the momentum is drawn from N(0, M); this is M⁻¹

class HMCSignals(Signal):                          # offered to adapters after each iteration; not stored by default
    accept_stat: SignalField[float]
    position: SignalField[np.ndarray]
    grad: SignalField[np.ndarray]
```

- **Fields are named as the step's algorithm names them.** No adapter expects a particular name (see [Adapters](#adapters)).
- **A subclass of `Param` or `Signal` is a frozen dataclass, without the decorator.** Each field's type is wrapped in `ParamField` or `SignalField`. A default is given with `param_field(default=...)` or `signal_field(default=...)`, which take the arguments of `dataclasses.field`.
- **A field accessed on the class gives a reference to it.** `HMCParams.step_size` is a `ParamRef[HMCParams, float]`, and `HMCSignals.accept_stat` is a `SignalRef[HMCSignals, float]`. On an instance, the same attribute gives the value, a `float`.
- **References are typed.** Type checkers know both types, so a binding to the wrong kind of field is flagged where the schedule is written. A reference is an attribute, not a string: an editor can find or rename every use of a field, and a typo raises `AttributeError` on the line that builds the schedule.

**The inverse mass matrix is a covariance.** HMC draws its momentum from N(0, M), and its kinetic energy is $\frac{1}{2} p^\top M^{-1} p$. Tuning sets $M^{-1}$ to an estimate of the posterior covariance. That is why the parameter is the inverse, and why its type is `Covariance`, the same type initialization uses for its approximation:

```python
class Covariance(ABC):                     # DiagCov, DenseCov, LowRankPlusDiag, ...
    def __matmul__(self, v: np.ndarray) -> np.ndarray: ...              # Σ v
    def diag(self) -> np.ndarray: ...
    def draw(self, rng: np.random.Generator) -> np.ndarray: ...         # x ~ N(0, Σ)
    def draw_inverse(self, rng: np.random.Generator) -> np.ndarray: ... # x ~ N(0, Σ⁻¹)
```

- HMC uses `draw_inverse` for the momentum, and `@` for the velocity $M^{-1}p$ and the kinetic energy. These are the operations of today's `QuadPotential` (`random`, `velocity`, `energy`) without the adaptation, which moves to the adapters. Today's `QuadPotentialDiag` and `QuadPotentialFull` are already built from a variance and a covariance.
- `Covariance` is an ordinary base class with concrete subclasses. A new structure, such as block-diagonal or Kronecker, is a new subclass plus the adapter that estimates it, with no change to the step.
- Because the type describes what is estimated, not how HMC uses it, the same estimators serve other steps: adaptive Metropolis binds `WelfordDense` to its proposal covariance. `default_params` can also start from the initialization's `Approximation.cov` as it is.
- A learned nonlinear transport map, as in nutpie's normalizing-flow adaptation, isn't a covariance: it changes the coordinates the log density is evaluated in. A step that supports one declares a separate parameter for it, with its own type and adapter. PyMC's NUTS doesn't in v1. nutpie's sampler has one, inside its own loop.

**How references work.** `Param` turns each subclass into a frozen dataclass, then puts a descriptor on the class for each field. The descriptor answers class access with a reference, and stays out of the way on instances. `Signal`, `SignalField`, `signal_field` and `SignalRef` are the same, for signals.

```python
@dataclass(frozen=True)
class ParamRef(Generic[O, T]):
    owner: type[O]                                 # the class the reference was taken from
    name: str                                      # the field
    def get(self, params: O) -> T:
        return getattr(params, self.name)


class ParamField(Generic[T]):
    def __init__(self, name: str):
        self.name = name

    @overload
    def __get__(self, obj: None, owner: type[O]) -> ParamRef[O, T]: ...
    @overload
    def __get__(self, obj: O, owner: type[O]) -> T: ...
    def __get__(self, obj, owner):
        return ParamRef(owner, self.name)          # only reached on class access, see below

    if TYPE_CHECKING:
        def __set__(self, obj: object, value: T) -> None: ...   # tells type checkers that __init__ takes a T


def param_field(*, default=MISSING, **kwargs) -> Any:
    return dataclasses.field(default=default, **kwargs)


@dataclass_transform(frozen_default=True, field_specifiers=(param_field,))
class Param:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in inspect.get_annotations(cls):  # a re-declared inherited field must not
            if name not in cls.__dict__:           # take its parent's descriptor as its default
                setattr(cls, name, dataclasses.field())
        dataclass(frozen=True)(cls)                # dataclass must see plain fields only
        for f in dataclasses.fields(cls):
            setattr(cls, f.name, ParamField(f.name))

    @classmethod
    def ref_to(cls, name: str) -> ParamRef[Self, Any]: ...   # raises on an unknown name
```

- **The dataclass comes first, the descriptors after.** A descriptor present while `dataclass` runs is taken for the field's default: dataclass would call `ParamField.__get__(None, cls)` and make the resulting `ParamRef` the default. That is why subclasses don't use the `@dataclass` decorator; `@dataclass(frozen=True)` on a subclass raises `TypeError`.
- **`dataclass_transform` only informs type checkers.** It tells them that subclasses of `Param` are frozen dataclasses, and that `param_field` declares a field. At run time it only records its arguments on the class.
- **Class access gives the reference; instance access never reaches the descriptor.** `HMCParams.step_size` calls `__get__(None, HMCParams)`. The generated `__init__` stores each value in the instance's `__dict__`, and a descriptor with only `__get__` ranks below the instance's `__dict__`, so `params.step_size` is an ordinary attribute read. This matters for signals, which are built after every iteration. Reads and construction cost about the same as for a plain frozen dataclass: 15 instead of 10 ns per read, and 146 instead of 134 ns to build a three-field signal.
- **`__set__` exists only for type checkers.** The typing spec takes the type of a descriptor-typed field's `__init__` parameter from `__set__`. Without it, checkers expect `__init__` to receive a `ParamField[float]`. At run time, a `__set__` would make every instance read go through `__get__`: 50 ns per read, and 275 ns to build a three-field signal. So type checkers see a data descriptor and the interpreter a non-data one. They agree on everything observable: `__init__` takes a `T`, an instance gives a `T`, the class gives a reference, and assignment fails because the dataclass is frozen.
- **References taken through a subclass.** `NUTSParams.step_size` and `HMCParams.step_size` have different owners but name the same hyperparameter. Once `check_schedule` has confirmed that a reference's owner is the step's `Params` or a class it inherits from, a hyperparameter is identified by its name. mypy 1.19 types an inherited field accessed through a subclass as its value (`float`), not as a reference; ty types it correctly. So bindings go through the class that declares the field.
- **`ref_to(name)`** builds a reference from a name known only at run time, for example in a loop or from a configuration file. Its value type is `Any`, so only `check_schedule` checks it.
- **Checked with mypy 1.19 and ty 0.0.86.** Both infer `ParamRef[HMCParams, float]` for `HMCParams.step_size` and `float` for `params.step_size`. Both flag a wrong `__init__` argument, a misspelt field, an assignment, and a step-size adapter bound to the covariance. `dataclasses.replace` and pickling work as usual. A bare default (`max_treedepth: ParamField[int] = 10`) works at run time, but both checkers reject it, hence `param_field`.
- This is the typing pattern of SQLAlchemy 2.0's `Mapped[int]`, where `User.id` is a column expression and `user.id` an int.

### Adapters

```python
@dataclass_transform(frozen_default=True, kw_only_default=True)
@dataclass(frozen=True)
class Adapter(ABC, Generic[ValueT, InputsT, AdaptStateT]):
    validity: ClassVar[Literal["warmup_only", "diminishing"]] = "warmup_only"

    param: ParamRef[Any, ValueT]               # the hyperparameter it tunes; ValueT is that field's type

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        dataclass(frozen=True, kw_only=True)(cls)   # a subclass's own fields are keyword-only

    @property
    def needs_approximation(self) -> bool:     # needs init_result.approximation from initialization
        return False

    @abstractmethod
    def read(self, signals: Signal) -> InputsT: ...     # picks its inputs out of the step's signals

    def init(self, current: ValueT, init_result: InitResult | None) -> AdaptStateT: ...
    def update(self, a: AdaptStateT, inputs: InputsT, comm: Comm) -> AdaptStateT: ...
    def propose(self, a: AdaptStateT) -> ValueT: ...    # the value the step uses in the next iteration
    def final(self, a: AdaptStateT) -> ValueT: ...      # the value the hyperparameter keeps after the phase

    def on(self, block: Step) -> OnBlock:               # puts it on one block of a compound step
        return OnBlock(block, self)
```

```python
DualAveraging(HMCParams.step_size, accept=HMCSignals.accept_stat, target_accept=0.8)
WelfordDiag(HMCParams.inverse_mass_matrix, draws=HMCSignals.position)

# The same algorithms, bound to other steps' hyperparameters
DualAveraging(MetropolisParams.scaling, accept=MetropolisSignals.accept_rate, target_accept=0.234)
WelfordDense(AdaptiveMetropolisParams.proposal_cov, draws=AdaptiveMetropolisSignals.position)

# Each adapter declares its references as typed fields, and reads its inputs through them
class DualAveraging(Adapter[float, float, DualAveragingState]):   # one input, so InputsT is float
    accept: SignalRef[Any, float]
    target_accept: float = 0.8

    def read(self, signals: Signal) -> float:
        return self.accept.get(signals)

class DrawsAndGrads(NamedTuple):
    draws: np.ndarray
    grads: np.ndarray

class FisherDiag(Adapter[Covariance, DrawsAndGrads, FisherDiagState]):
    draws: SignalRef[Any, np.ndarray]
    grads: SignalRef[Any, np.ndarray]

    def read(self, signals: Signal) -> DrawsAndGrads:
        return DrawsAndGrads(self.draws.get(signals), self.grads.get(signals))
```

- **An adapter is bound when it is constructed.** Its first argument says which hyperparameter it tunes. Each of its inputs gets a keyword argument that says which signal feeds it.
- **Subclasses become frozen dataclasses without a decorator**, as with `Param`.
  - `__init_subclass__` makes each subclass a frozen dataclass whose own fields are keyword-only. `Adapter` itself is an ordinary dataclass, so `param` stays positional, and a subclass of a subclass works the same way.
  - `dataclass_transform` tells type checkers the same thing. mypy and ty both see `param` as positional and the other arguments as keywords, and both flag a missing `param`, a signal passed by position, and an assignment to a field.
  - Decorating a subclass with `@dataclass(frozen=True)` as well raises `TypeError`.
- **Each reference is a field of its own, with its own type.** A reference held in a container, such as a dict of signals, would lose its type, and `check_schedule` couldn't find it.
- **Its code never sees the step's field names.** `read` picks the adapter's inputs out of the signals through its references. It returns them as `InputsT`: the value itself for a single input (a `float` for `DualAveraging`), and a small named tuple for several. The loop passes the result to `update`. That is how one `DualAveraging` tunes NUTS's step size or a Metropolis step's scaling, and how each step can keep its algorithm's names.
- **`InputsT` types `update` in each adapter.** Inside `FisherDiag.update`, `inputs.grads` is an `np.ndarray`. It has to be a type parameter: a subclass that narrowed a base `update(inputs: Mapping[str, Any])` to `DrawsAndGrads` would break substitutability, and mypy and ty both reject that override. For the same reason, `read` takes any `Signal`: an adapter doesn't know which step it serves.
- **Types only check a binding, they never choose a field.** Two `float` fields can't be confused, because the binding names one of them. The check happens twice:
  - When the schedule is written, a type checker flags a binding to the wrong kind of field, such as `DualAveraging` on `inverse_mass_matrix`, or fed from `position`.
  - At setup, `check_schedule` checks the same thing again, for users who don't run a type checker and for references built with `ref_to`. An adapter object doesn't carry its type parameters, so `check_schedule` reads them from its class. The annotations say what each reference must point to (`accept: SignalRef[Any, float]`), and the class's generic arguments give `ValueT` (`Adapter[float, float, DualAveragingState]`).
  - Both apply the same rule: the field must have the type the adapter declares. So `WelfordDiag`, an `Adapter[Covariance, ...]`, can't tune a field declared as `DiagCov`, although its `final` returns one. No planned step declares a covariance that narrowly.
  - At setup, types match when they are equal once their arguments are dropped, and a missing type, `Any` or a type variable matches any type (see [Validation](#validation)).
- **A step's `default_adapters` binds PyMC's adapters to its own fields**, so most users never write a binding. A custom schedule writes one per adapter, or starts from the presets below. An adapter holds configuration only, so the same adapter object can appear in several phases; each phase starts it with a fresh `AdaptState`.
- **`validity` and `needs_approximation` describe the algorithm.** `validity` is fixed for a class. `needs_approximation` is a property, because it can depend on the configuration: for example, if `ShrunkDense` could shrink toward the initialization's approximation instead of the current value.
- **Few people write adapters.** Each one writes a `read` of a line or two, and one with several inputs also writes a named tuple for them.
- Adapters are pure, like steps. `AdaptState` is serializable and saved in checkpoints.
- `comm` lets an adapter pool its estimate across chains, for example one inverse mass matrix shared by all chains. For independent adaptation it is the identity.

**Presets.** Next to each step, PyMC provides adapters already bound to the step's fields, with every setting at its default. The step's `default_adapters` takes them from there, and applies its adaptation settings:

```python
# pymc/step_methods/v7/hmc/adapters.py, imported as hmc_adapters
step_size = DualAveraging(HMCParams.step_size, accept=HMCSignals.accept_stat)
diag_mass_matrix = WindowedDiag(HMCParams.inverse_mass_matrix, draws=HMCSignals.position)
dense_mass_matrix = WindowedFull(HMCParams.inverse_mass_matrix, draws=HMCSignals.position)

replace(hmc_adapters.step_size, target_accept=0.9)      # dataclasses.replace: the preset, with one setting changed


class NUTS(Step[...]):
    adaptation_settings = ("target_accept", "mass_matrix_adapter")

    def __init__(
        self,
        vars=None,
        *,
        target_accept: float | None = None,
        mass_matrix_adapter: Adapter | Literal[False] | None = None,
        max_treedepth=10,
        ...,
    ): ...

    def default_adapters(self):
        step_size = hmc_adapters.step_size
        if self.target_accept is not None:
            step_size = replace(step_size, target_accept=self.target_accept)
        if self.mass_matrix_adapter is False:     # the inverse mass matrix stays at its default_params value
            return (step_size,)
        return (step_size, self.mass_matrix_adapter or hmc_adapters.diag_mass_matrix)
```

- **Users change a default through the step**, for example `pm.NUTS(target_accept=0.9)` or `pm.NUTS(mass_matrix_adapter=hmc_adapters.dense_mass_matrix)`. A custom schedule uses the presets directly.
- **A preset is an adapter**, so it goes straight into a phase. `replace` raises at once on a misspelt setting. That is why every adapter setting has a default. A `functools.partial` would not be an adapter until it is called, and ty doesn't check calls to one.
- **`None` keeps the preset's default.** `mass_matrix_adapter=False` turns mass-matrix adaptation off, which is what the deprecated `init="advi"` and `init="map"` translate to.

**Adapters on a block.** In a compound step, each adapter is also put on one block (see [Compound steps](#compound-steps)):

```python
@dataclass(frozen=True)
class OnBlock:
    block: Step                                # one block of a compound step
    adapter: Adapter

    def __post_init__(self):
        check_binding(self.adapter, type(self.block))   # Validation rules 1–2, where the binding is written
```

- **`check_binding` is in `pymc.tuning.validation`**, with `check_schedule`, and applies the same type rule (see [Validation](#validation)).
- **The adapter stays unchanged**, so one preset can go on several blocks.
- **Only a runtime check can verify this link.** An adapter's references are typed `ParamRef[Any, ...]`, so they don't record which step class they belong to.

**`propose` and `final`.** While its phase runs, an adapter's `propose` gives the value the step uses in the next iteration. When the phase ends, `final` gives the value the hyperparameter keeps. The two often differ:

- `DualAveraging` explores with a noisy step size (`propose`) and hands over the average of its iterates (`final`), as today's NUTS does at the end of tuning.
- `WelfordDiag` keeps proposing the covariance it started with while it accumulates draws, and hands over its new estimate at the end. So the covariance changes only between phases. That starting covariance can have any structure, so `WelfordDiag` tunes a `Covariance` field, and only its `final` is sure to return a `DiagCov`.
- `WindowedDiag` proposes a new covariance after every iteration, and its `final` is the latest one.
- `MetropolisTune` keeps legacy `Metropolis`'s timing. A tuning due after iteration k·interval takes effect from iteration k·interval + 1. So a tuning that falls due at the phase's last iteration is never applied, and its `final` returns the scaling in effect.

In the table, "Produces" is what `final` returns. Every covariance adapter tunes a `Covariance` field.

| Adapter | Produces | Inputs | Typical binding |
|---|---|---|---|
| `DualAveraging(target_accept)` | `float` | `accept` | NUTS `step_size`, from `accept_stat` |
| `WindowedDiag()`, `WelfordDiag()` | `DiagCov` | `draws` | NUTS `inverse_mass_matrix`, from `position` |
| `WindowedDiagGrad()`, `FisherDiag()` (nutpie-style) | `DiagCov` | `draws`, `grads` | NUTS `inverse_mass_matrix`, from `position` and `grad` |
| `WindowedFull()`, `WelfordDense()` | `DenseCov` | `draws` | NUTS `inverse_mass_matrix`, from `position` |
| `ShrunkDense(toward="current", shrinkage)` | `DenseCov` | `draws` | NUTS `inverse_mass_matrix`, from `position` |
| `LowRank(k)` | `LowRankPlusDiag` | `draws`, `grads` | NUTS `inverse_mass_matrix`, from `position` and `grad` |
| `MetropolisTune(interval=100)` | `np.ndarray` | `accepted` | Metropolis `scaling`, from `accepted`; the default of PyMC's `Metropolis` |
| `AcceptanceScale(target_rate)` | `np.ndarray` | `accept` | random-walk `scale`, from `accept_prob`; opt-in, through a schedule |

**`MetropolisTune(param, *, accepted, interval=100)` is legacy Metropolis's tuning rule**, and the default adapter of PyMC's v7 `Metropolis`. Every `interval` iterations, it multiplies the scaling by a factor chosen from the acceptance rate since the last tuning, as legacy `Metropolis` does. `AcceptanceScale`, Robbins–Monro on the log scale, is opt-in, through a schedule. Its steps shrink, so it declares `validity="diminishing"`.

**`WindowedDiag` and `WelfordDiag` estimate the same thing, but are used differently:**

- `WindowedDiag` is today's PyMC scheme, and covers a whole tuning phase on its own. It keeps two overlapping running estimates. After every iteration it updates the covariance from the older one, and at the end of each of its internal windows it drops the older estimate and starts a new one.
- `WelfordDiag` is Stan's estimator for a single window. It is meant for a sequence of window phases, one adapter per phase, as in `stan_windows` below.
- `WindowedFull` and `WelfordDense` are the dense versions of the two.

### Phases and schedules

```python
@dataclass(frozen=True)
class Phase:
    name: str
    adapters: tuple[Adapter | OnBlock, ...] = ()   # empty → hyperparameters fixed; OnBlock in a compound
    until: StopCondition = Iterations(0)
    warmup: bool = True                         # draws flagged as warmup in storage
    record: bool = True                         # store this phase's draws at all
    allow_invalid_adaptation: bool = False      # explicit opt-out; recorded in the output

Schedule = Sequence[Phase]                      # or an iterable, for schedules built lazily
```

**The default schedule** is the same for every step: a tuning phase with the step's default adapters, then a sampling phase.

```python
def default_schedule(step, tune: int | None, draws: int) -> Schedule:
    tune = step.default_tune if tune is None else tune
    return [
        Phase("tune", step.default_adapters(), Iterations(tune)),
        Phase("sample", (), Iterations(draws), warmup=False),
    ]
```

**How a phase starts.** Each adapter starts from `current`, the value its hyperparameter has when the phase starts: the value from `default_params` in the first phase, and the value the previous phase handed over after that.

- The initialization result (`init_result`) goes only to the adapters of the first phase that tunes their hyperparameter. In later phases they get `init_result=None`, and continue from what was handed over.
- So in Stan's windows, the second window's estimator starts from the first window's estimate, and not again from ADVI's approximation.
- The same rule gives Stan's step-size restart at every window, and the hand-off from one estimator to the next.

```python
# Stan's windowed adaptation, for any step: the caller passes the two bound adapters
def stan_windows(
    step_size: Adapter,
    covariance: Adapter,
    tune=1000,
    init_buffer=75,
    term_buffer=50,
    base_window=25,
):
    phases = [Phase("fast-init", (step_size,), Iterations(init_buffer))]
    for i, w in enumerate(doubling_windows(tune - init_buffer - term_buffer, base_window)):
        phases.append(Phase(f"slow-{i}", (step_size, covariance), Iterations(w)))
    phases.append(Phase("fast-term", (step_size,), Iterations(term_buffer)))
    return phases

step_size = DualAveraging(HMCParams.step_size, accept=HMCSignals.accept_stat, target_accept=0.8)
imm, pos = HMCParams.inverse_mass_matrix, HMCSignals.position

schedule = stan_windows(step_size, WelfordDiag(imm, draws=pos))

# Diagonal → strongly regularized dense → full dense
schedule = [
    Phase(
        "diag",
        (step_size, WelfordDiag(imm, draws=pos)),
        Iterations(200),
    ),
    Phase(
        "reg",
        (step_size, ShrunkDense(imm, draws=pos, toward="current", shrinkage=0.9)),
        Iterations(300),
    ),
    Phase(
        "full", (step_size, WelfordDense(imm, draws=pos)), Iterations(500)
    ),
    Phase(
        "sample", (), Iterations(1000) | EssAtLeast(400), warmup=False
    ),
]
```

`ShrunkDense(toward="current")` shrinks toward whatever the previous phase handed over; here that is the diagonal estimate.

### Validation

Binding checks run in two places:

- **`OnBlock` runs rules 1–2 when it is constructed**, against its block's type, through `check_binding` (`pymc.tuning.validation`). A wrong binding on a block fails at the line that wrote it.
- **`check_schedule(schedule, step, init, capabilities)` runs at setup**, before compilation, and checks the whole schedule. It repeats a type checker's binding checks, for users who don't run one and for references built with `ref_to`. It also makes the checks that need the step being sampled, the initialization or the sampler, which can't run earlier. A schedule built lazily can only be checked phase by phase, as it is produced.

Each adapter's step is the block its `OnBlock` names, or the step being sampled for an adapter on its own. `check_schedule` checks that:

1. every adapter's `param` refers to a field of its step's `Params`, or of a class it inherits from, whose type is the adapter's `ValueT`. The field's type is read from its annotation (`ParamField[Covariance]` gives `Covariance`);
2. every `SignalRef` among an adapter's fields refers to a field of its step's `Signals` with the type the adapter's annotation declares (`accept: SignalRef[Any, float]` needs a `float` field);
3. every block an `OnBlock` names is a block of the step being sampled, and in a compound's schedule every adapter is on a block;
4. each phase has at most one adapter per hyperparameter, identified by its block and the field's name;
5. every adapter in a phase with `warmup=False` declares `validity != "warmup_only"`, unless the phase sets `allow_invalid_adaptation=True`;
6. run-scoped stop conditions are only used with samplers that can evaluate them;
7. every adapter with `needs_approximation=True` is in the first phase that tunes its hyperparameter, and initialization provides an approximation (`provides_approximation`);
8. every phase is bounded: `phase.until.max_iterations()` isn't `None` (see [Stop conditions](#stop-conditions));
9. every recorded phase with `warmup=True` comes before the first recorded phase with `warmup=False`, because the trace backends that PyMC's storages are built on keep a chain's warmup draws as one block at its front (from M3; see [Storage](#storage)).

**When types match**, in rules 1 and 2: the field's type and the one the adapter declares are equal once their arguments are dropped, so `np.ndarray` matches an `np.ndarray` with a dtype. A missing type, `Any` or a type variable matches any type, so an adapter that leaves `ValueT` open fits any field.

Before `check_schedule`, setup rejects an explicit schedule given together with `draws` or `tune`, or with a step or block that sets an adaptation setting. A sampler that runs its own warmup has no schedule setting at all, so a schedule can't reach it (see [The sampler contract](#the-sampler-contract)).

### Stop conditions

```python
class RunView(Protocol):                 # a read-only view of the draws stored so far
    def to_datatree(self) -> DataTree: ...


class StopCondition(ABC):
    @property
    @abstractmethod
    def scope(self) -> Literal["chain", "run"]: ...
    @abstractmethod
    def done(self, progress: PhaseProgress, run: RunView | None) -> bool: ...
    @abstractmethod
    def max_iterations(self) -> int | None: ...   # the bound it sets on a phase, if any

    def __or__(self, other: "StopCondition") -> "AnyOf": ...    # AnyOf((self, other))
    def __and__(self, other: "StopCondition") -> "AllOf": ...   # AllOf((self, other))


@dataclass(frozen=True)
class AnyOf(StopCondition):              # a | b | ...: done when any part is
    conditions: tuple[StopCondition, ...]

@dataclass(frozen=True)
class AllOf(StopCondition):              # a & b & ...: done when every part is
    conditions: tuple[StopCondition, ...]


@dataclass(frozen=True)
class PhaseProgress:                     # one chain's position in the schedule
    phase_idx: int
    iteration: int = 0                   # iterations done in this phase
    elapsed: float = 0.0                 # seconds spent in this phase, across resumes
    def advance(self, seconds: float) -> Self: ...   # one more iteration, which took `seconds`
```

- **Built-in conditions:** `Iterations(n)`, `EssAtLeast(400, var_names=...)`, `WallTime(minutes=30)`.
- **A condition subclasses `StopCondition`**, and gets `|` and `&` from it, as a stage gets `>>` from `InitStrategy`. Whoever writes a condition imports `PhaseProgress` from PyMC anyway, so a protocol would spare them nothing.
- **Combinations flatten:** `(a | b) | c` and `a | (b | c)` are both `AnyOf((a, b, c))`. An empty combination raises.
- **The loop measures the time, and `PhaseProgress` only adds it up.** `advance(seconds)` takes how long the iteration took. So `PhaseProgress` stays a plain value that a checkpoint saves whole, with no clock reading in it, which a resumed run couldn't use anyway. Tests can also drive `WallTime` without a clock.
- **Every phase is bounded.** Its stop condition must set a maximum number of iterations, so `max_iterations()` isn't `None`, and setup raises for a phase that has none (see [Validation](#validation)). So storage can allocate each chain's arrays for the whole run at `begin`, and trim them in `finalize`, and arrays never grow during a run (see [Storage](#storage)).
  - `Iterations(n)` sets `n`. `EssAtLeast` and `WallTime` set none, so a phase combines them with one: `Iterations(5000) | EssAtLeast(400)`.
  - `a | b` is bounded if either part is, by the smaller bound. `a & b` is bounded only if both parts are, by the larger one.
  - A step that ends on its own gets a bound too: the largest number of iterations it may take. So do `SMCSampler`'s stages, through `max_stages`. A chain that reaches it before `is_finished` ends unfinished, and the run report warns (see [Termination](#termination)).
- **Chain-scoped conditions**, such as iterations or wall time per chain, only need the chain's `PhaseProgress`. The loop checks them after every iteration.
- **Run-scoped conditions**, such as ESS, need draws from all chains. The sampler evaluates them at control points, with a `RunView`: a read-only view of the draws stored so far. When one holds, the sampler ends the phase in every chain, at a consistent point for coupled chains (see [Driving the loop](#driving-the-loop)).
- **A combination is run-scoped if any part is.** Inside the loop, `run` is `None` and a run-scoped condition counts as not done. So `Iterations(2000) | EssAtLeast(400)` ends a chain's phase at 2,000 iterations in the loop, or earlier when the sampler sees enough ESS.

## Output: `DrawBatch`, storage and monitor

### The common output format

Draws leave a sampler in short batches, and each batch is written to storage as soon as it is complete. A batch is never the whole posterior, except when a sampler can only hand over its draws at the end. There are two batch types, one for each side of postprocessing:

```python
@dataclass(frozen=True)
class RawDraws:                         # what a sampler emits: consecutive draws of one chain
    chain: int
    draw_start: int                     # index of the first draw in the chain
    phase: str                          # a batch never spans two phases
    warmup: bool
    structure: Hashable | None          # None: the model's structure never changes
    space: Literal["unconstrained_raveled", "unconstrained", "constrained"]
    values: Mapping[str, np.ndarray]    # (draw, *shape): the sampled variables only, in `space`
    stats: Mapping[str, np.ndarray]     # (draw, *shape); ArviZ sample_stats names where they exist


@dataclass(frozen=True)
class DrawBatch:                        # what storage writes: the same draws after postprocessing
    chain: int
    draw_start: int
    phase: str
    warmup: bool
    structure: Hashable | None
    values: Mapping[str, np.ndarray]    # (draw, *shape): constrained variables and deterministics
    stats: Mapping[str, np.ndarray]     # (draw, *shape)
```

The pipeline:

```
external output ──translator──► RawDraws ──┐
internal samplers ────────────► RawDraws ──┴──bundle.postprocess──► DrawBatch ──► ChainWriter.write
```

- **Samplers emit the sampled variables only.** For PyMC's steps, that's the position in the step's space. Postprocessing unravels and untransforms them, and computes the deterministics.
- **PyMC owns postprocessing**, so coords, dims and deterministics come out the same whichever sampler produced the draws. It runs in the worker or in the calling process, as the sampler chooses (see [Storage](#storage)).
- **External libraries return whatever they like**, such as Arrow tables or dicts of JAX arrays. The plugin's translator converts that to `RawDraws`.

**What a batch holds.**

- **Consecutive draws of one chain.** Chains never wait for each other, and a fast chain's batches reach storage before a slow chain's. A source that runs chains in lockstep, such as a JAX loop vectorized over chains, splits its output by chain. The arrays are views, so nothing is copied.
- **One phase and one structure.** `phase`, `warmup` and `structure` hold for every draw in the batch, so each array is dense, and shapes can change from one batch to the next.

**When a batch is closed.** A sampler closes a chain's current batch:

- when it holds `storage.draws_per_batch` draws;
- when the phase or the structure changes;
- before every checkpoint: the ones the loop saves at each phase end and at the chain's end, and the ones the sampler takes, a stop included.

The batch is then postprocessed and written straight away. So durable storage holds every draw up to the chain's last closed batch, and a crash loses at most the batch that was still open. Resuming goes back to the last checkpoint (see [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)). `ZarrTrace` already works this way: each chain buffers its draws and writes them every `draws_per_chunk` draws (`pymc/backends/zarr.py:153-228`).

A sampler that can only hand over its draws at the end (`streaming_output=False`) emits all its batches when it finishes. If the process dies during such a run, that sampler's draws are lost, whatever the storage.

**Models whose structure changes.** `structure` is the key the step reports for its current state, such as the number of mixture components (see [Models that change during a run](#models-that-change-during-a-run)). `postprocess` uses it to pick the compiled functions for that structure. Storage sees from it when variable names or shapes change, and a storage with `variable_shapes=False` raises at the first batch whose shapes it can't store.

### Storage

Every storage subclasses one base class, so PyMC's storages and third-party ones meet the same contract, and the conformance kit checks it. The details are finalized in M3.

A storage has two parts:

- **The `Storage` object stays in the calling process** and runs the run's lifecycle: it starts or resumes the run, finishes it, and gives the result.
- **Each chain writes through its own `ChainWriter`**, which runs wherever the storage allows: in the chain's worker process, or in the calling process.

```python
class Storage(ABC):
    draws_per_batch: int                     # a full batch, for each chain
    checkpoint_every: int | None             # draws between checkpoints; None: only the required ones

    @property
    @abstractmethod
    def capabilities(self) -> StorageCapabilities: ...   # per instance: zarr on disk and in memory differ

    # In the calling process, during setup
    @abstractmethod
    def begin(self, spec: RunSpec, run: RunRecord) -> None: ...   # a new run
    @abstractmethod
    def resume(self) -> StoredRun | None: ...            # the run it already holds; None if it holds none;
                                                         # raises for a run whose sampler saves no checkpoints

    # In the calling process, to extend a finished run; the defaults raise
    def reopen(self) -> StoredRun: ...                   # the finished run it holds; raises otherwise
    def extend(self, spec: RunSpec, run: RunRecord) -> None: ...   # grows the arrays; rewrites the run record

    @abstractmethod
    def chain_writer(self, chain: int) -> ChainWriter: ...

    # In the calling process, at the end, and for reading
    @abstractmethod
    def finalize(self, report: RunReport) -> None: ...
    @abstractmethod
    def to_datatree(self) -> DataTree: ...               # during a run: every batch written so far
    def result(self) -> DataTree:                        # what pymc.sample returns
        return self.to_datatree()


class ChainWriter(ABC):                      # one per chain; picklable when capabilities.worker_writes
    @abstractmethod
    def write(self, batch: DrawBatch) -> None: ...
    @abstractmethod
    def save_checkpoint(self, record: CheckpointRecord) -> None: ...   # its draws are already written
    def close(self) -> None: ...                                 # flush, when the chain ends


@dataclass(frozen=True)
class StorageCapabilities:
    durable: bool              # outlives the process: needed to resume after a crash
    variable_shapes: bool      # can store draws whose shapes change during a run
    worker_writes: bool        # worker processes write to it directly; no draws go to the calling process


@dataclass(frozen=True)
class RunRecord:                             # what begin stores once, for a resume
    sampler_name: str
    fingerprint: str                         # the bundle's
    spec: Encoded                            # Sampler.record(spec)
    checkpoint_format: str | None            # the codec's format; None: the sampler saves no checkpoints


def run_record(sampler: Sampler, spec: RunSpec) -> RunRecord:
    codec = sampler.checkpoint_codec
    return RunRecord(sampler.name, spec.bundle.fingerprint, sampler.record(spec),
                     codec.format if codec is not None else None)


@dataclass(frozen=True)
class CheckpointRecord:                      # a checkpoint as stored: a header storage reads, and a payload
    chains: tuple[int, ...]                  # the chains it holds: one, or a shard's
    draw: int                                # draws stored before it, in each of its chains; resume drops later ones
    progress: PhaseProgress                  # the checkpoint's ChainCheckpoint fields, copied by the recorder
    boundary: Literal["phase_end", "end"] | None
    format: str                              # the sampler's codec, when the checkpoint was saved
    payload: Encoded                         # only the sampler's codec decodes it


@dataclass(frozen=True)
class StoredRun:                             # what resume returns: still encoded
    run: RunRecord
    chains: Mapping[int, CheckpointRecord]   # each chain's latest; a shard's chains share one record
    allow_pickle: bool = False               # set by the storage's opt-in; only LegacyStep needs it

    def decode(self, codec: CheckpointCodec[CkptT]) -> "Checkpoint[CkptT]": ...   # raises for another format family


@dataclass(frozen=True)
class Checkpoint(Generic[CkptT]):            # what Sampler.resume receives: decoded by its codec
    run: RunRecord
    chains: Mapping[int, CkptT]              # each chain's latest; a shard's chains share one payload
```

Storage reads only the headers and the run record's sampler name and fingerprint. It writes every `Encoded` payload natively, as arrays and attributes, and never interprets one.

**Who calls what, where and when.**

| Call | Called by | Where | When |
|---|---|---|---|
| `begin(spec, run)` | `start_sampling` | calling process | once for a new run, after `sampler.setup` and before `sampler.start` |
| `resume()` | `start_sampling` | calling process | once, before `begin`; a storage that already holds a run resumes it instead |
| `reopen()`, `extend(spec, run)` | `start_extending` | calling process | once each, to extend a finished run, before `sampler.start` |
| `chain_writer(chain)` | the sampler | calling process | once per chain, in `start` |
| `ChainWriter.write`, `ChainWriter.save_checkpoint` | the chain's `ChainRecorder` | the chain's worker with `worker_writes`; otherwise the calling process | for each closed batch, and at each checkpoint |
| `finalize(report)` | the sampler | calling process | once, after every chain has ended, before `monitor.on_finish` |
| `to_datatree`, `result` | the user, `RunHandle.result` | calling process | at any time |

**`begin` prepares a new run.**

- It stores the run record: the sampler's name, the bundle's fingerprint, and the spec as the sampler encoded it (`Sampler.record`). On resume, the sampler rebuilds the spec from it (`Sampler.resume`; see [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)). `ZarrTrace`'s `_sampling_state` group holds part of this today.
- It creates the groups and arrays for the draws and the stats. The bundle describes what postprocessing produces, with the names, shapes, dtypes, dims and coords of the variables (`spec.bundle.output_layout()`), and the spec declares the stats (`spec.stats`). The layout also holds the groups that don't change during a run, such as `observed_data` and `constant_data`, with the dims of their variables, so they reach the result as today.
- **It allocates each chain's arrays for the schedule's bound**: the sum of `max_iterations()` over the phases that record (see [Stop conditions](#stop-conditions)). `finalize` trims them to the draws taken. So arrays never grow during a run, and workers write to them without touching shared metadata. In zarr, chunks that are never written take no space, so allocating the bound costs nothing on disk.
- It marks the run as running (see the status and lock below).

**`resume` reopens a run the storage already holds.** It loads what `begin` recorded and each chain's latest checkpoint, drops the draws stored after them, and marks the run as running again. It returns `None` for a storage that holds no run, and setup then calls `begin`.

**Checkpoints are saved per chain**, by the writer that writes the chain's draws.

- A chain's draws and its checkpoints go through one path, in order, so a checkpoint never refers to draws that aren't stored yet. If the draws went through the controller while the worker wrote the checkpoints, a checkpoint could get ahead of them.
- Independent chains checkpoint without any coordination.
- **A storage keeps only each chain's latest checkpoint.** Each new one replaces the last, whatever saved it. Nothing is lost: the values a phase ends with, such as the tuned step size and mass matrix, stay in the state, so every later checkpoint holds them too.
- `resume` returns a `StoredRun`: the run record plus each chain's latest `CheckpointRecord`, still encoded. `start_sampling` decodes it, with the sampler's codec, into the `Checkpoint` that `Sampler.resume` receives. For coupled chains, `resume` uses the latest iteration that every shard of the group saved.

**How a storage reaches the workers.** The `Storage` object never leaves the calling process.

- **With `worker_writes`, the sampler pickles each chain's writer to the chain's worker**, as `_mp_sample` does today with `ZarrChain` (`pymc/sampling/mcmc.py:1644-1657`). A writer holds only what it needs to reopen the store, such as a path or the names of shared-memory segments, just as a bundle rebuilds its functions when it is unpickled.
- **Without it, the writer stays in the calling process.** The worker sends each closed batch to the controller, which calls the writer.
- **Either way, only progress and warnings go to the calling process for every draw.** Today, every draw's point and stats go through the shared buffer and the `write_next` / `writing_done` handshake, even when zarr records in the worker (`pymc/sampling/parallel.py:268-273`).
- **Without `worker_writes`, the sampler still chooses where postprocessing runs.** In the worker, the deterministics are computed in parallel, but more data is sent. In the calling process, less is sent, but the work is serial, as with today's `NDArray` (`pymc/backends/ndarray.py:108`). PyMC's samplers postprocess in the worker.

**Status and lock.**

- **No lock between chains.** A chain's writer only touches that chain's data. Zarr chunks shaped `(1, draws_per_chunk, *shape)` already keep two chains from writing the same chunk.
- **Shared metadata is written only by the calling process:** the run's status, and the arrays' sizes.
- **A run status.** `begin`, `resume` and `extend` write `"running"`, and `finalize` writes the final one.
- **Durable storage is locked for the whole run.** `begin`, `resume` or `reopen` takes the lock in the calling process: a lock file next to the store, through the `filelock` package. The operating system releases it if the process dies. So when a run starts on a durable storage:
  - if the lock is held, another run is using the storage, and setup raises;
  - if the status is `"running"` and the lock is free, the previous run died, and the new run resumes from its last checkpoints;
  - if the status is `"finished"`, setup raises. `pm.extend` reopens a finished run instead (see [Extending a finished run](#extending-a-finished-run)).

  Object stores such as S3 have no file locks. There only the status is checked, so two runs on one store aren't detected.
- **Reads during a run are the only thing to lock inside a process.** `to_datatree` can be called from the user's thread while the controller writes, and it returns complete batches only.

**`finalize` and the run report.** `finalize` is called once, after every chain has ended. It flushes, stores the report, writes the final status and releases the lock. Writing after it raises.

```python
@dataclass(frozen=True)
class RunReport:
    status: Literal["finished", "stopped", "cancelled", "failed"]
    draws: Mapping[int, Mapping[str, int]]   # chain → phase name → draws taken; replaces tuning_steps
    sampling_time: float                     # seconds, as today
    warnings: tuple[SamplingWarning, ...]    # as the monitor received them
    convergence: ConvergenceReport | None    # today's run_convergence_checks; None if skipped
    versions: Mapping[str, str]              # pymc, pytensor, and the plugin's library
```

The sampler builds the report. The convergence checks need the draws, so they read them from storage after the last chain has ended and before `finalize`. The monitor receives the same report in `on_finish`.

**PyMC's storages.** From M3, they are built on today's trace backends:

| Storage | Built on | Durable | Workers write to it | Checkpoints |
|---|---|---|---|---|
| `MemoryStorage` (default) | `NDArray`, `pymc.sample`'s default backend today; replaces `idata_kwargs` | no | open: through shared memory, or not at all (see below) | each chain's latest, as arrays and attributes in a group of the returned `DataTree`; `MemoryStorage.from_datatree(dt)` resumes from them |
| `ZarrStorage(path)` | `ZarrTrace`, which `trace=ZarrTrace(...)` passes today | yes | yes | each chain's latest, in `ZarrTrace`'s `_sampling_state` group, written at every phase end and chain end, every `checkpoint_every` draws, and whenever the run stops or `RunHandle.checkpoint()` is called |
| `TraceStorage(backend)` | an mcbackend `Backend`, which `trace=` takes today | as the backend: yes for ClickHouse, no for mcbackend's in-memory NumPy backend | no, as today | each chain's latest; where mcbackend keeps them is open |

- **`TraceStorage` is one `Storage` over any trace backend** (the name is open). It wraps one `IBaseTrace` per chain (`pymc/backends/base.py`), the interface that `NDArray`, `ZarrChain` and mcbackend's `ChainRecordAdapter` all implement. A chain's `ChainWriter` passes each batch to the chain's trace, one draw at a time (`IBaseTrace.record`), and `ChainWriter.close` closes it. `MemoryStorage` and `ZarrStorage` are thin layers over it, with `NDArray` and `ZarrTrace`. So mcbackend and `ZarrTrace` stay supported.
- **The storage keeps what no backend has:** the run record, each chain's latest checkpoint, `resume`, `reopen` and `extend`, the status and the lock.
- **`to_datatree` goes through today's conversion.** For `NDArray` and mcbackend, it merges the chains in a `MultiTrace` and converts it with `to_inference_data`; for zarr, it calls `ZarrTrace.to_inferencedata`. So the default result is `pymc.sample`'s by construction. That includes an interrupted run: `_choose_chains` (`pymc/backends/base.py:623`) drops short chains when that keeps more draws in all, where M1's `MemoryStorage` trims every chain to the shortest.
- **M1's `MemoryStorage`, in `pymc/storage/memory.py`, is interim.** Its per-chain arrays repeat what `NDArray` does (`pymc/backends/ndarray.py`), and its `to_datatree` repeats `DataTreeConverter` (`pymc/backends/arviz.py:282`). The rest of it, the run record, the checkpoints, resume, extend and the run's lifecycle, has no counterpart in any backend. M3 replaces it with `TraceStorage` over `NDArray`, which keeps that rest, under the same name.
- **In M1, `MemoryStorage` keeps the run record and each chain's latest checkpoint in memory only.** They aren't in the `DataTree` it returns, and it can't reopen or extend a run. The checkpoint group and `from_datatree` come in M3, and resuming and extending in M4.

**What the backends need, in M3.** All three share these gaps:

- **They record finished values.** Each compiles its own point function and postprocesses inside `record` (`pymc/backends/base.py:186`, `pymc/backends/zarr.py:455`, `pymc/backends/mcbackend.py:73`). In v7, the bundle's `postprocess` does that, so the backends record what it gives. `NDArray` and `ZarrChain` already accept `fn=`, and `point_list_to_multitrace` (`pymc/backends/ndarray.py:224`) already feeds `NDArray` finished values through a pass-through function. `ZarrTrace.init_trace` gains a parameter so it doesn't compile its own.
- **They take the stats a step declares.** `ZarrTrace.init_trace(step=...)` and mcbackend's `make_runmeta_and_point_fn(step=...)` read a legacy step's `stats_dtypes_shapes`. Each gains an entry point that takes `Step.stats`, a mapping of names to `Stat`.
- **`NDArray` stores stats with a shape.** Today it stores scalar stats only (`pymc/backends/ndarray.py:88`), and `LegacyStep` stacks a stat that several blocks of a compound step share.
- **Warmup is one block at the front of each chain.** All three keep one array per chain for warmup and kept draws, and split them at a single count; `ZarrTrace` rewrites every array at the end to do it (`pymc/backends/zarr.py:729`). So `check_schedule` requires every recorded warmup phase to come before the first recorded phase that isn't warmup (see [Validation](#validation)). PyMC's schedules already do.
- **None of them stores checkpoints.** `TraceStorage` keeps the run record and the checkpoints: for `NDArray`, in memory and in a group of the returned `DataTree`; for zarr, in `ZarrTrace`'s `_sampling_state` group, which today holds only `draw_idx`, `tuning_steps`, the sampling times and the chain.
- **`ZarrTrace` keeps loading the stores that today's `pm.sample(trace=ZarrTrace(...))` writes**, which have no run record and no checkpoints.
- **The converter takes the stat names.** Its renames are a fixed table today (`pymc/backends/arviz.py:425`), while a v7 stat declares its own `arviz_name`, so the converter takes a rename map instead. Today, `trace=ZarrTrace()` doesn't rename at all: its stats keep a `sampler_0__` prefix, and an extra `in_warmup` stat appears. Whether `ZarrStorage` keeps those names is open.

**How workers write to `MemoryStorage` is open.** With `NDArray` underneath, there are two ways:

- **`NDArray`'s arrays go in shared memory**, allocated at `begin` for the schedule's bound, so `ProcessRunner` workers write their batches to them directly. This is today's shared buffer without the per-draw handshake.
  - Pages are only backed once written, on Linux and macOS, so the unused part of the bound costs no memory. On Windows, the whole bound counts against the commit limit when the segment is created.
  - Containers often limit shared memory, Docker to 64 MB by default, and writing past the limit kills the worker with `SIGBUS` instead of raising. So `begin` checks that the bound fits in the space available, and otherwise keeps its arrays in the calling process, where the controller writes the batches the workers send (`worker_writes=False`).
  - `finalize` trims the arrays, and the result's arrays are views of the segments, so nothing is copied.
  - Checkpoints don't fit in a segment sized in advance, so a worker sends them to the controller, after the draws they follow are in shared memory. So a checkpoint still never gets ahead of its draws.
- **Or the default starts with `worker_writes=False`.** Workers send each closed batch to the controller, which writes it. That is still far less traffic than today's handshake, which sends every draw.

**Capabilities and settings.**

- **A `ZarrStorage` on an in-memory zarr store is neither durable nor written to by workers**, as today (`pymc/sampling/mcmc.py:1648`). That is why capabilities belong to the instance.
- **The batch size and the checkpoint interval are storage settings**, because their cost depends on where the data is written. The sampler reads both.
  - For `ZarrStorage`, `draws_per_batch` is the length of a chunk along the draw axis, as `ZarrTrace`'s `draws_per_chunk` is today. Its chunks are `(1, draws_per_chunk, *shape)` (`pymc/backends/zarr.py:305`), so each batch fills exactly one chunk.
  - The sampler checkpoints at the next control point once the interval has passed.
- **What a storage can't store raises.** For example, draws whose shapes change during a run go to a storage with `variable_shapes=False`: the write fails with a clear error instead of truncating or padding the data.

**What `pymc.sample` returns.** It returns a `DataTree`: the storage's `result()`. A storage passed as `storage=` is filled in place, so a user who wants the storage object itself keeps a reference to it:

```python
storage = ZarrStorage("run.zarr")
dt = pm.sample(storage=storage)       # dt is storage.result(); storage now holds the run
```

### Monitors

A monitor shows how a run is going while it runs: how many draws each chain has taken, which phase of the schedule each chain is in, and which warnings have come through. At the end, it reports how the run finished.

Monitors only observe. They never change the run: draws go to storage, and stopping early is a stop condition of the schedule (see [Stop conditions](#stop-conditions)).

**The events.** Every sampler, PyMC's or an external one, reports at most the same five events, so one monitor works with all of them. Each event has its own standard arguments:

| Event | Method | When | What it receives |
|---|---|---|---|
| start | `on_start(info)` | once, before any chain's first iteration | `RunInfo`: the sampler, the algorithm and its stats, the schedule, and where each chain starts |
| progress | `on_progress(event)` | for each chain, regularly while it runs | `ProgressEvent`: the chain, its position in the schedule, and its monitored stats |
| phase end | `on_phase_end(event)` | for each chain, after a phase's last iteration and before the next phase's first | `ProgressEvent`: the same, with the phase's final values |
| warning | `on_warning(warning)` | when a chain reports a warning | `SamplingWarning`: the chain, where it was, and the warning |
| finish | `on_finish(report)` | once, after every chain has ended and after `storage.finalize` | `RunReport` (see [Storage](#storage)) |

```python
class Monitor:                                   # every method is optional; the defaults do nothing
    progress_interval: float = 0.1               # seconds: the most often it wants progress

    def on_start(self, info: RunInfo) -> None: ...
    def on_progress(self, event: ProgressEvent) -> None: ...
    def on_phase_end(self, event: ProgressEvent) -> None: ...
    def on_warning(self, warning: SamplingWarning) -> None: ...
    def on_finish(self, report: RunReport) -> None: ...


@dataclass(frozen=True)
class RunInfo:
    sampler: str                                 # Sampler.name
    capabilities: SamplerCapabilities            # e.g. progress per draw, per chunk or only at the end
    description: str                             # spec.description: the algorithm, e.g. its steps and their variables
    stats: Mapping[str, Stat]                    # spec.stats: what progress events and warnings can carry
    schedule: ResolvedSchedule                   # phase names; each phase's bound is
                                                 # phase.until.max_iterations()
    start: Mapping[int, PhaseProgress]           # chain → where it starts: phase 0, unless resuming


@dataclass(frozen=True)
class ProgressEvent:
    chain: int
    progress: PhaseProgress                      # phase index, iterations in the phase, seconds in it
    stats: Mapping[str, Any]                     # the stats declared with monitor=, summarized over the
                                                 # phase; empty when the sampler has no live_stats


@dataclass(frozen=True)
class SamplingWarning:
    chain: int
    progress: PhaseProgress                      # where the chain was when the warning fired
    warning: SamplerWarning                      # today's class, as the warning stat holds it
```

- **The draws taken** are in each event's `progress`: the iterations done in the current phase. A monitor adds up the earlier phases from their phase ends.
- **Every phase is bounded** (see [Stop conditions](#stop-conditions)), so a progress bar always has a total. For `Iterations(2000) | EssAtLeast(400)` it is 2,000, and the bar completes early if the ESS target is reached first.
- **Warnings come from the declared stats** (`spec.stats`: the step's, or those of a sampler that runs its own loop). A stat declared with `warning=True` that fires during an iteration, such as a divergence's details, becomes a `SamplingWarning`. The run's convergence checks come once, in the report.
- **The run handle's `progress()` returns the same events:** each chain's latest `ProgressEvent` (see [The run handle](#the-run-handle)).

**When and where the methods are called.**

- **Only in the calling process, one call at a time.** A monitor is never pickled. `InlineRunner` calls it from the thread that drives the chains, `ProcessRunner` from its controller thread, and an external sampler from the thread that translates its library's progress (if there is any). A monitor needs no lock for its own state.
- **The order is fixed.** `on_start` comes first and `on_finish` last, and nothing comes before or after them. Each chain's events come in order: a phase's progress events, then its phase end, then the next phase's. Chains have no order relative to one another.
- **`on_finish` is always called**, also when the run is stopped, cancelled or fails: `report.status` says which. Only a calling process that dies skips it.
- **Monitor methods must return quickly.** They run on the thread that drives the chains or forwards their batches, so a slow monitor slows the run.
- **A monitor that raises is logged and stops getting events.** The run and the other monitors go on (see `MonitorGroup` below).

**Progress is thinned where the chain runs.** Today every draw's stats go to the calling process, where the progress bar picks what to show. Instead, each chain's `ChainRecorder` (see [The canonical loop](#the-canonical-loop)) does this where the chain's draws arrive, which for PyMC's samplers is next to the chain:

- **It summarizes the stats over the phase.** Each stat declared with `monitor=` says how: `"last"` for a step size, `"sum"` for a count such as divergences, `"mean"` for an acceptance rate. Steps keep no counters (see [The contract](#the-contract)), so the recorder keeps the summaries. They replace each step's `_progressbar_config` and `_make_progressbar_update_functions`.
- **It sends a progress event at most every `progress_interval` seconds**, at a control point. A chain's last position is always sent, and phase ends and warnings are never held back.
- **Because the stats are summaries, a skipped event loses nothing.** A monitor can thin progress further on its own, as `FileMonitor` does.
- **So what workers send to the calling process doesn't grow with the number of draws**, only with the run's length in seconds.

**PyMC's monitors.**

| Monitor | What it does | Replaces |
|---|---|---|
| `ProgressBarMonitor(display=..., theme=...)` | one bar per chain, or one for all, with a column for each monitored stat. A chain's bar turns red at its first warning, as it does today at its first divergence. | today's progress bars for MCMC, nutpie and SMC; `progressbar_theme`; the `progressbar="combined"`, `"split+stats"`, … displays |
| `LogMonitor()` | through the `pymc` logger: a line when the run starts and one when it finishes, each warning at its level, and the convergence checks | today's log lines, such as `Multiprocess sampling (4 chains in 4 jobs)` and `Sampling 4 chains for … took 12 seconds`, and `log_warning_stats` |
| `FileMonitor(path="sample.log", mode="w", interval=30, level="info")` | writes the run to a file, one line per event, by default `sample.log` in the working directory: each chain's progress with the draws it has taken, at most every `interval` seconds, the phase ends, the warnings and the report (see below) | nothing: today a batch job loses its progress |
| `CallbackMonitor(fn)` | calls `fn(trace=..., draw=...)` after every draw, as `callback=` does today | `callback=`, during its deprecation |

- **`ProgressBarMonitor` keeps today's display backends:** rich in a terminal and in Jupyter, and marimo's own in marimo. One monitor serves every sampler, since they all report the same events. Today nutpie and SMC each have their own progress bar manager.
- **`CallbackMonitor` is the one monitor that needs every draw.** While it is in use, PyMC's samplers send every draw to the calling process, as they do today. External samplers raise for it, as `nuts_sampler` does today. A `KeyboardInterrupt` raised in `fn` stops the run, as it does today.

**Several monitors at once.** `monitor=[ProgressBarMonitor(), FileMonitor("run.log")]` sends every event to each monitor, in the list's order. Setup wraps the list in a `MonitorGroup` (`pymc/monitors/group.py`), so a sampler always receives one monitor. Its `progress_interval` is the smallest of theirs.

- **A monitor that raises stays in the group.** `MonitorGroup.monitors` is a tuple that never changes. The exception is logged, and kept in the parallel list `MonitorGroup.errors`, which holds `None` for each monitor that still gets events. The monitor gets no more events, and the others aren't affected.
- **`revive()` clears the errors**, so every monitor gets events again. A revived monitor has missed the events in between.

**The default monitors.** Setup chooses them:

- **In an interactive session**, when stdout is a terminal or the code runs in a Jupyter, IPython or marimo kernel: `ProgressBarMonitor()` and `LogMonitor()`.
- **Otherwise**, as in a batch job (SLURM, `nohup`, CI), which has no terminal to draw a bar on: `FileMonitor()` and `LogMonitor()`. So the progress goes to `sample.log` in the working directory. The path is logged through the `pymc` logger when the run starts. To write elsewhere, pass the monitors: `monitor=[FileMonitor("logs/run.log"), LogMonitor()]`.
- **`progressbar` only shapes the defaults.** `False` leaves out the progress monitor, bar or file. A string such as `"combined"` configures the bar.
- **`quiet=True`**, deprecated, leaves out `LogMonitor`.
- **`monitor=` replaces the defaults.** `monitor=[]` is a silent run. Passing `progressbar` together with `monitor=` raises.

**What `FileMonitor` writes.** Each line has a level, on the scale of Python's `logging` module, and `FileMonitor` writes the lines at or above its `level`:

| Line | Level |
|---|---|
| the run's start: the sampler, the algorithm, the chains, and each phase's bound | always written |
| each chain's progress, at most every `interval` seconds: its phase, the draws it has taken in the phase and in the run, each out of its bound, the time spent, and its monitored stats | `INFO` |
| each phase end, with the values the phase ended with | `INFO` |
| each warning | its own, as today: `"debug"` for a divergence's details, `"warn"` for a bad acceptance rate, `"critical"` for a bad energy |
| the report: the status, the draws per phase, the time taken and the convergence checks | always written |

For example, a progress line in plain text (whether lines are plain text or JSON is still open):

```text
2026-12-02T10:31:05 node12 pid=4711 INFO chain=2 phase=tune draws=512/1000 total=512/2000 elapsed=41s diverging=0 step_size=0.31
```

- **The default, `level="info"`, shows how far along the run is.** It writes the progress, the phase ends, and every warning except the debug ones. Divergences still show, as a count among the progress line's monitored stats. `level="debug"` adds each divergence's details, and `level="warning"` leaves only the problems.
- **The start and the report are always written**, whatever the level, because they mark where a run begins and ends in the file. A run whose last line isn't its report ended without `on_finish`: its process died.
- **`level` uses `logging`'s scale, not the `logging` module.**
  - It takes a level's name or number, `"info"` or `logging.INFO`. A warning's level is `SamplerWarning.level`, which today's `log_warning` already maps to `logging`'s levels (`pymc/stats/convergence.py:187`).
  - `FileMonitor` writes its own file, and filters its own lines. So the user's logging configuration doesn't change what it writes, and its progress lines never reach the `pymc` logger's handlers, such as the console.
  - Going through the `pymc` logger is `LogMonitor`'s job, and there the logging configuration decides what is shown.
  - Writing its own file is also what gives `FileMonitor` the guarantees below: one complete line per write under a lock, a flush per line, and its file mode.

**Where `FileMonitor` writes, and how runs share a file.**

- **A run has one writer.** Only the calling process writes, and only one event at a time (see above). Workers never touch the file.
- **The user chooses the file.** `FileMonitor(path)` writes wherever `path` says, so a test can point it at a temporary directory that is removed afterwards. Without a path, it writes to `sample.log` in the working directory.
- **By default, it overwrites the file** (`mode="w"`), so the file holds the latest run only. A resumed run's log replaces the one of the run it resumes.
- **`mode="a"` appends instead.** A resumed run then continues the earlier log, and several runs can share a file, for example when every task of an array job writes to one path.
  - Each event is one complete line, written in a single call under a lock file (`filelock`, as durable storage uses). So lines from different processes never interleave, even on network file systems, where appending isn't atomic.
  - Each line starts with the time, the host and the process id, so the runs can be told apart.
  - With `mode="w"`, runs that share a file erase each other's lines.
- **The file is emptied when the run starts, not at setup.** Setup only checks that it can write the file, so a run that fails during setup leaves the previous log in place.
- **Each line is flushed as it is written**, so the file is up to date when a job is killed.
- **A `FileMonitor` the user passes raises at setup if it can't write**, for example on a read-only file system. Setup checks this before compiling anything. A default one that can't write its file is left out, with a log line, so a run doesn't fail only because of its progress log.

External samplers will be the stress test for both the Storage and Monitor contracts. They report at a coarser granularity, they can't honour every control, and they bring their own output formats.

## How PyMC's samplers run

PyMC's MCMC sampler, `StepSampler`, runs every chain through the canonical loop, `run_chain`. Its runner decides where: `InlineRunner` in the calling thread, `ProcessRunner` in worker processes. `SMCSampler` runs its own loop, `run_smc_chain`, on the same runners (see [SMC](#smc)).

### The canonical loop

`run_chain` runs one chain. For a population step, it runs one shard of a group, and its state is that shard's `PopulationState`. In plain terms:

1. **`step.init` completes the state.** Setup created the state from a starting position, the hyperparameters and an RNG (`State.new`). `init` computes the fields derived from the position, such as the log density and its gradient, so that the first transition doesn't have to. A resumed chain starts from the state saved in its checkpoint.
2. **For each phase, in order:**
   1. **The phase's adapters start.** Each starts from its hyperparameter's current value. An adapter on a hyperparameter that no earlier phase tuned also receives the initialization result (see [Phases and schedules](#phases-and-schedules)). A chain resumed in the middle of a phase takes its adapter states from the checkpoint instead.
   2. **Iterations run** until the phase's stop condition holds, the step reports that it is finished, or the sampler ends the phase. In each iteration:
      1. `step.transition` gives a new state, its stats and its signals;
      2. each adapter reads its inputs from the signals, updates its state and proposes a value, and the proposed values replace the hyperparameters in the state;
      3. the draw and its stats go to the chain's recorder;
      4. the loop hands control back to the sampler, at a *control point* (see [Driving the loop](#driving-the-loop)).
   3. **The phase ends.** Each adapter's final value replaces its hyperparameter. The chain's recorder then writes the open batch and saves a checkpoint, so storage holds the values the phase ended with, the position in the schedule and the state.
3. **The chain ends.** `step.finalize` gives the chain's final state, and the recorder saves it in a last checkpoint.

Besides the step, the bundle and the state, the loop uses four types.

**The resolved schedule.** Setup's `resolve_blocks` turns each phase into a `ResolvedPhase`. Each adapter, or `OnBlock`, becomes a slot holding its block's position, so the loop finds the block in the state and the signals by position:

```python
@dataclass(frozen=True)
class AdapterSlot:
    block: int | None             # the position of the adapter's block in a compound step; None otherwise
    adapter: Adapter

    @property
    def key(self) -> tuple[int | None, str]:     # the hyperparameter it tunes: block and field name
        return (self.block, self.adapter.param.name)


@dataclass(frozen=True)
class ResolvedPhase:
    phase: Phase                     # as written: name, until, warmup, record
    slots: tuple[AdapterSlot, ...]   # one per entry of phase.adapters, in order


ResolvedSchedule = Sequence[ResolvedPhase]   # or an iterable, resolved phase by phase if lazy
```

**`PhaseProgress`** is the chain's position in the schedule. Stop conditions read it (see [Stop conditions](#stop-conditions)).

**The control point** holds everything a checkpoint needs from the chain. It is a step sampler's checkpoint type, so it extends `ChainCheckpoint`, which gives it `progress` and `boundary` (see [The sampler contract](#the-sampler-contract)):

```python
@dataclass(frozen=True, kw_only=True)
class ControlPoint(ChainCheckpoint):
    state: StepState                             # the next iteration consumes it: snapshot() it to keep it
    adapter_states: tuple[Any, ...] | None       # one per slot of the current phase; None between phases

    @classmethod
    def fresh(cls, state: StepState) -> Self:    # a chain that hasn't started yet
        return cls(progress=PhaseProgress(phase_idx=0), state=state, adapter_states=None)
```

- **After every iteration, the loop yields one**, and the sampler acts on it (see [Driving the loop](#driving-the-loop)). Its `adapter_states` are those of the current phase's adapters.
- **At a phase end and at the chain's end, the loop builds one with `boundary` set and saves it itself.** It doesn't yield it. Its `progress` is where the phase ended, and its `adapter_states` are `None`, because the phase's adapters are done. A chain resumed from it starts the next phase from scratch, or, after `"end"`, has nothing left to run.

**The chain's recorder.** The sampler gives each chain a `ChainRecorder`, or each shard of a group one for all its chains. It isn't the storage. It carries the chains' draws and checkpoints to storage, and their events to the monitor. Every sampler uses it: step samplers feed it from `run_chain`, and a sampler that runs its own loop feeds it from that loop.

```python
class ChainRecorder(Generic[CkptT]):             # one per chain, or per shard of a group; PyMC's, used by every sampler
    def __init__(
        self,
        chains: tuple[int, ...],                 # the chains it serves: one, or a shard's members in member order
        spec: RunSpec,                           # bundle: postprocesses each closed batch; stats: what to
                                                 # summarize and what warns; schedule: the phases
        codec: CheckpointCodec[CkptT] | None,    # the sampler's checkpoint_codec; None: checkpoint() raises
        writers: Mapping[int, ChainWriter],      # one per chain it serves: the chain's, or one that forwards
                                                 # to the controller
        monitor: Monitor,                        # the run's, or one that forwards to the controller
        draws_per_batch: int,                    # storage.draws_per_batch
    ): ...

    # Draws, in iteration order
    def record(self, phase: Phase, point: CkptT, stats: Stats) -> None: ...   # one iteration; its draws are
                                                                              # point.state.position
    def record_draws(self, draws: RawDraws) -> None: ...     # consecutive iterations of one of its chains,
                                                             # from a library's loop; M5

    # Phase ends, the chain's end, and checkpoints
    def checkpoint(self, payload: CkptT) -> None: ...        # writes the open batch, then saves the payload;
                                                             # raises without a codec
    def boundary(self, kind: Literal["phase_end", "end"]) -> None: ...   # the same, without saving a payload; M5
    def flush(self) -> None: ...                             # writes the open batch, for a chain that ends
                                                             # without a checkpoint
```

- **In M1, `ChainRecorder` has `record`, `checkpoint` and `flush`.** `record_draws` and `boundary` come in M5, with the first sampler that runs its own loop.
- **In M1, a `ChainRecorder` serves exactly one chain:** `ChainRecorder(chain: int, spec, codec, writer: ChainWriter, monitor, draws_per_batch)`. Its `chains` property returns `(chain,)`, for the checkpoint's header. The signature above, with `chains` and one writer per chain, comes with population steps in M6, when one recorder serves a shard's members.
- **`record` adds the iteration's draw to each chain's open batch**, unless the phase has `record=False`. For a shard, it splits the position, and the stats that have a member axis, into one draw per chain. Either way, it updates the summaries of the stats declared with `monitor=`, and reports progress and warnings (see [Monitors](#monitors)). It closes the batch, and sends it on to be postprocessed and written, when the batch is full or when `step.structure(state)` changes (see [The common output format](#the-common-output-format)).
- **`record_draws` takes a library's draws, already translated to `RawDraws`** (see [The common output format](#the-common-output-format)). They must continue the chain from its next draw. It adds them to the open batch and closes batches by the same rules. It also summarizes their stats and reports their warnings, as `record` does.
- **`checkpoint` closes the open batch and sends it on, then encodes the payload with the codec and saves it** with the chain's `ChainWriter.save_checkpoint`.
  - In that order, storage holds every draw up to the checkpoint.
  - The header comes from the payload's `ChainCheckpoint` fields, its position and boundary, plus the chains it serves and the number of draws it has stored for each.
  - A shard's checkpoint is one record for all its chains. The recorder writes every chain's open batch first, then saves the record through its first chain's writer, and storage returns it as the latest checkpoint of each chain it lists.
  - The recorder raises unless the payload's position is that of the last iteration it received. For `run_chain` this holds by construction. For a sampler that runs its own loop, it catches a library state taken at another draw than the ones delivered.
  - Encoding is the snapshot, done before returning, so the loop can go on with the state (see [RNG and ownership](#rng-and-ownership)).
  - Without a codec, it raises. A sampler that saves no checkpoints calls `boundary` instead.
- **`boundary` is a phase end or the chain's end without a checkpoint**, for a sampler that can't save one. It writes the open batch and tells the monitor, so storage holds every draw, but a resume can't start from it.
- **`flush` writes the open batch**, for a chain that ends without a checkpoint, such as one that is cancelled or fails. So storage holds every draw the chain recorded.
- **Phase ends and the chain's end are ordinary checkpoints.** Storage needs nothing special for them: each replaces the chain's previous checkpoint, like any other. The loop always saves them, so a resume never repeats a phase that has ended. From then on, the hyperparameters the phase tuned, such as the step size and the mass matrix, are in the state, and every later checkpoint holds them. The sampler saves the others: every `checkpoint_every` draws, on `RunHandle.checkpoint()`, and before a stop (see [Driving the loop](#driving-the-loop)).
- **The boundary also tells the monitor.** A phase end, from a checkpoint with `boundary="phase_end"` or from `boundary("phase_end")`, sends `on_phase_end`. The chain's end sends the chain's last progress event.
- **Coupled chains end a phase at the same iteration**, on every shard of a group, so their phase-end checkpoints form a consistent cut (see [Consistent cuts](#consistent-cuts)).
- **It raises for a call out of order**: draws that don't continue the chain, or anything after the chain's end. So a sampler that feeds it can't break a chain's order.

**Who builds the recorders.** The sampler builds one for each chain, or for each shard of a group, when it starts, where the draws arrive. Storage and the monitor never meet: each recorder takes its chains' writers and the run's monitor, and joins them.

| Where the chain's draws arrive | `writers` | `monitor` |
|---|---|---|
| `InlineRunner` | `storage.chain_writer(chain)` for each chain it serves | the run's monitor |
| A `ProcessRunner` worker, storage with `worker_writes` | `storage.chain_writer(chain)`, pickled to the worker | a stand-in that sends each event through the worker's pipe; the controller calls the run's monitor |
| A `ProcessRunner` worker, otherwise | a stand-in that sends each batch and checkpoint through the pipe; the controller calls `storage.chain_writer(chain)` | the same |
| A library's own loop, through the sampler in the calling process | `storage.chain_writer(chain)` | the run's monitor |

- **It builds the chain's events, where the draws arrive:** a `ProgressEvent` for progress and for each phase end, and a `SamplingWarning` for each warning (see [Monitors](#monitors)).
- **The sampler builds the run's events itself, in the calling process:** the `RunInfo` before any chain starts, and the `RunReport` after every chain has ended.
- **So samplers differ only in what feeds the recorders.**
  - PyMC's two samplers differ only in the stand-ins.
  - A sampler that runs its own loop translates its library's draws to `RawDraws` for `record_draws`, and its phase changes into `boundary` calls, or into `checkpoint` calls if it can save its own state.
  - It calls all its recorders from one thread, because they call the monitor, which takes one call at a time (see [Monitors](#monitors)).
- **One class for every sampler means the rules for each chain have one implementation:** batching, postprocessing, stat summaries, thinning progress, warnings and order. A sampler that runs its own loop only translates its library's output.

The loop:

```python
def run_chain(
    step: Step,
    bundle: CompiledBundle,
    schedule: ResolvedSchedule,
    init_result: InitResult,
    recorder: ChainRecorder,
    start: ControlPoint,                         # ControlPoint.fresh(state), or a chain's latest checkpoint
    comm: Comm = IDENTITY,                       # used by population steps and by adapters that pool
) -> Generator[ControlPoint, Literal["end_phase"] | None, None]:
    if start.boundary == "end":
        return                                       # resuming a chain that had already ended
    state = step.init(start.state, bundle)
    progress = start.progress
    lap = stopwatch()                            # lap(): the seconds since its last call
    tuned: set[tuple[int | None, str]] = set()   # hyperparameters an earlier phase tuned
    for phase_idx, resolved_phase in enumerate(schedule):
        # Set up the phase's adapters. Those tuned here for the first time get the init_result
        first = {slot.key for slot in resolved_phase.slots} - tuned
        tuned |= first
        if phase_idx < start.progress.phase_idx or (
            phase_idx == start.progress.phase_idx and start.boundary == "phase_end"
        ):
            continue                                 # resuming: this phase had already ended
        if phase_idx == start.progress.phase_idx and start.adapter_states is not None:
            progress, adapter_states = start.progress, start.adapter_states   # resuming mid-phase
        else:
            progress = PhaseProgress(phase_idx)
            adapter_states = tuple(
                slot.adapter.init(
                    current(state, slot), init_result if slot.key in first else None
                )
                for slot in resolved_phase.slots
            )
        command = None                               # what the sampler sends at a control point
        while not (
            command == "end_phase"                                   # sent by the sampler
            or resolved_phase.phase.until.done(progress, run=None)   # run-scoped conditions are the sampler's
            or step.is_finished(state)
        ):
            state, stats, signals = step_once(step, state, bundle, comm)
            adapter_states = tuple(
                slot.adapter.update(
                    adapter_state, slot.adapter.read(at(signals, slot.block)), comm
                )
                for slot, adapter_state in zip(resolved_phase.slots, adapter_states)
            )
            state = with_params(
                state,
                {
                    slot.key: slot.adapter.propose(adapter_state)
                    for slot, adapter_state in zip(resolved_phase.slots, adapter_states)
                },
            )
            progress = progress.advance(lap())
            point = ControlPoint(progress=progress, state=state, adapter_states=adapter_states)
            recorder.record(resolved_phase.phase, point, stats)
            command = yield point
            lap()                                    # time spent paused doesn't count
        # The phase ends: fix the tuned values, and save them in a checkpoint
        state = with_params(
            state,
            {
                slot.key: slot.adapter.final(adapter_state)
                for slot, adapter_state in zip(resolved_phase.slots, adapter_states)
            },
        )
        recorder.checkpoint(
            ControlPoint(progress=progress, state=state, adapter_states=None, boundary="phase_end")
        )
    # The chain ends: save its final state in a last checkpoint
    recorder.checkpoint(
        ControlPoint(progress=progress, state=step.finalize(state, bundle), adapter_states=None, boundary="end")
    )

def step_once(step, state, bundle, comm):        # a population step also receives comm
    if isinstance(step, PopulationStep):
        return step.transition(state, bundle, comm)
    return step.transition(state, bundle)


def at(x, block):                                # a block's entry in a compound's state or signals
    return x if block is None else x[block]


def current(state, slot):                        # the current value of the hyperparameter a slot tunes
    return slot.adapter.param.get(at(state, slot.block).params)


def with_params(state, values):                  # values: {(block, field name): value}
    ...                                          # replaces those hyperparameters, block by block
```

- **Every argument is required except `comm`.** For chains that don't interact, it is the identity (see [Cross-chain communication](#cross-chain-communication)).
- **The loop evaluates only chain-scoped stop conditions.** It calls `until.done` with `run=None`, so a run-scoped condition counts as not done there. The sampler evaluates those and ends the phase (see [Driving the loop](#driving-the-loop)).
- **The loop never touches storage, the monitor or other chains directly.** Everything leaves through `recorder`, `comm` and the yielded control points.

### Driving the loop

`run_chain` is a generator. Calling it runs nothing. Each `next()` runs one iteration and returns its `ControlPoint`. Between two calls, the chain waits at a control point, and the sampler acts on it only there:

- **Pause:** stop calling `next()`. **Resume:** call it again.
- **Checkpoint:** call `recorder.checkpoint(point)` with the chain's latest control point. It writes the open batch and saves a snapshot of the point (see [The canonical loop](#the-canonical-loop)). The sampler checkpoints every `storage.checkpoint_every` draws, when `RunHandle.checkpoint()` is called, and before a stop; the loop itself checkpoints at every phase end and at the chain's end. Independent chains checkpoint on their own; coupled chains at a consistent cut.
- **Stop:** checkpoint, then close the generator (`close()`).
- **Cancel:** close the generator without a checkpoint.
- **End a phase:** call `send("end_phase")` instead of `next()`. The loop ends the current phase without running another iteration, as if its stop condition had held, and goes on with the next phase.
  - This is how a run-scoped stop condition takes effect. At control points, the sampler evaluates the phase's `until` with a `RunView` of the draws stored so far, and sends `"end_phase"` to each chain once it holds.
  - Coupled chains get it at the same iteration, on every shard of a group (see [Consistent cuts](#consistent-cuts)).

Everything between two control points is one synchronous unit of work: a sampler can't interrupt an iteration.

**Starting each chain.** A sampler starts each chain, or each group, from its fresh state, or from where the checkpoint left it:

```python
for chains, state in spec.states.items():       # (ch,) for a chain step; a group's chains for a population step
    start = (
        spec.checkpoint.chains[chains[0]]        # a ControlPoint, decoded by StepCheckpointCodec
        if spec.checkpoint and chains[0] in spec.checkpoint.chains
        else ControlPoint.fresh(state)           # when resuming, the starting state from the run record
    )
    loop = run_chain(
        spec.step,
        spec.bundle,
        spec.schedule,
        spec.init_result,
        recorder_for(chains),
        start,
        comm,
    )
```

- **A sharded group runs one `run_chain` per shard.** The sampler splits the group's start with `state.shard(rank, size)`, and gives each shard a recorder for its chains and a `comm` that joins the shards.
- **A resumed group can run on another number of shards.** The sampler first joins the shards' checkpoints from the latest consistent cut (`PopulationState.join`), then splits them again.

So the `Checkpoint` that `Sampler.resume` receives, decoded from what `storage.resume()` returns, holds each chain's latest checkpoint, plus the run record, with the `InitResult` and the starting states in it. A chain that crashed before its first checkpoint starts again from its starting state. A chain whose latest checkpoint is its end has nothing left to run, and `run_chain` returns at once (see [Storage](#storage) and [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)).

This design doesn't prevent a future sampler that **lowers the loop to JAX or numba**. There, the loop will have no generator. Its control points are chunk boundaries, every K iterations, and the same rules apply (see [Lowering the loop](#lowering-the-loop-to-an-accelerated-language-future)).

### PyMC's samplers and runners in v1

| Sampler | Used for | Its loop |
|---|---|---|
| `StepSampler` | MCMC with PyMC's steps; the default | The canonical loop, `run_chain`: one generator per chain, or per shard of a group. |
| `SMCSampler` | SMC, and `sample_smc` | Its own loop of stages, `run_smc_chain`, one generator per chain (see [SMC](#smc)). |

| Runner | Used for | How it drives the generators |
|---|---|---|
| `InlineRunner` | one core or one chain, debugging, Pyodide | In the calling thread, advanced round-robin. It never runs by itself: whoever waits for the result drives it (see below). Its `ChainRecorder`s call each chain's `ChainWriter` and the monitor directly. |
| `ProcessRunner` | the default when `cores > 1` and `chains > 1` | One worker process per running chain, or per shard of a group, up to `cores` at a time; further chains wait their turn. Each worker drives its chain's generator. |

**A runner knows nothing about steps or SMC.** It drives generators that yield at control points, and owns the run's status, its controls, cancellation, finalization and done callbacks. So both samplers share both runners, and `pymc/smc/parallel.py` goes away (see [SMC](#smc)). Runners are PyMC's own in v1, not an extension contract.

When a sampler has no runner, `for_run` chooses one as PyMC chooses today (`pymc/sampling/mcmc.py:904-907`, `1138` and `1220`):

```python
def default_runner(cores: int | None, chains: int | None) -> Runner:
    cores = cores or min(4, os.cpu_count() or 1)
    chains = chains or max(2, cores)
    return ProcessRunner() if cores > 1 and chains > 1 else InlineRunner()
```

- **The chosen `ProcessRunner` reads `cores` from the request**, so the two can't disagree. It starts at most `min(cores, chains)` workers, as today.
- **`cores` is a limit, so a single chain honours any value.** `pm.sample(chains=1, cores=4)` runs inline, as it does today. `InlineRunner` raises for `cores > 1` only when more than one chain runs.
- **A runner's own `cores` counts for the default number of chains**: `max(2, cores or runner.cores or min(4, CPUs))`. So `sampler=StepSampler(runner=ProcessRunner(cores=6))` runs six chains, as `cores=6` does.
- **The runner isn't part of the algorithm**, so it isn't recorded with the run. A run started inline can be resumed or extended in worker processes, and the other way around: the draws are the same, because each chain's RNG is in its state.

How `InlineRunner` runs:

- **It never starts a run by itself.** It has no thread or process to run in. So `start` only prepares the chains and returns the handle, with the status `"pending"`, and the run advances only while something drives it:
  - **`result()` drives it synchronously**, in the calling thread, until the run is done. So `pymc.sample`, which is `start_sampling(...).result()`, runs inline as it does today.
  - **`wait_async()` drives it as an asyncio task** on the running event loop. The task yields to the loop between chunks of iterations, at control points, so other code on the loop keeps running while it samples. The handle creates the task the first time `wait_async()` is called and keeps it, so cancelling the code that awaits doesn't end the run, as with every sampler.
  - Tests and the conformance kit can also advance it one iteration at a time.
- **Why it can't schedule itself.** If `start_sampling` started a task whenever an event loop is running, `pymc.sample` would hang in Jupyter and in Pyodide, where a loop always runs. `result()` would block the loop's thread, waiting for a task that only that thread can run.
- **`result()` while a task drives the run** waits for the task when it is called from another thread. From the loop's own thread it raises instead of hanging, because the task can't advance while `result()` blocks it.
- **`wait_async()` awaits the task directly.** It doesn't wrap the handle's `concurrent.futures.Future` as for other samplers, because no other thread is involved.
- **The controls are flags read at control points**, as with every sampler. While `result()` drives the run, they come from monitors or from other threads. While a task drives it, they come from any code on the loop, such as a dashboard's task or a widget's callback. So in Pyodide, which has no other threads, `sample_async` is how the controls stay reachable during a run.
- **Ctrl+C.** While `result()` drives the run in the main thread, it installs a SIGINT handler for the duration of the run, and restores the previous one afterwards.
  - The first Ctrl+C calls `stop()`, which takes effect at the next control point, so every chain saves a checkpoint.
  - The second raises `KeyboardInterrupt` at once, which acts as `cancel()`.
  - Without the handler, the `KeyboardInterrupt` would be raised inside a chain's transition and end that chain's generator, so the chain couldn't reach a control point to save its checkpoint.
- **`SMCSampler` follows the same rules** when it runs its chains inline.

How `ProcessRunner` works:

- **Workers run freely**, with no handshake for each draw. Each worker:
  - drives its chain's `run_chain`, and checks its control inbox at every control point without blocking;
  - writes its batches through the chain's own `ChainWriter` when the storage has `worker_writes`, and otherwise sends them to the controller;
  - sends progress, at most every `progress_interval` seconds, and warnings to the controller.

  The current `write_next` / `writing_done` handshake only exists because the shared buffer is reused.
- **A controller thread** in the calling process:
  - waits on all worker pipes plus a wake-up pipe;
  - forwards events to the monitor;
  - writes the batches of workers that can't write to the storage themselves;
  - evaluates run-scoped stop conditions, and sends `"end_phase"` through the workers' control inboxes;
  - implements the `RunHandle` controls.

  No asyncio event loop is needed internally, so execution behaves identically in scripts, IPython and Jupyter, which already runs its own loop.
- **Orphan detection:** a worker exits when its pipe to the parent reaches EOF. This covers a parent that was killed; daemon processes only clean up when the parent exits normally.

**What M1 ships.** M1 has `StepSampler` on `InlineRunner`:

- **Until `ProcessRunner` arrives in M4, `for_run` always picks `InlineRunner`.** So `cores > 1` raises when more than one chain runs.
- **`run_request(model, request)`**, in `pymc/sampling/run.py`, is the part of `setup_sampling(...).start()` after translation (see [Body](#body)). Until M4 translates `pymc.sample`'s arguments, `make_request(**arguments)` stands in for the translation: it builds a `SampleRequest` with defaults for the arguments not given, and records the given ones in `given`.
- **`StepRunSpec.states` is keyed by chain**, `Mapping[int, StepState]`, until population steps key it by groups of chains in M6. For the same reason, each chain has a `ChainRecorder` of its own, built for one chain and its `ChainWriter` (see [The canonical loop](#the-canonical-loop)).
- **`StepSampler.record`** records the description, the step, the schedule, the seeds, the initialization result and each chain's starting state (see [What a sampler does](#what-a-sampler-does)).

## Cross-chain communication

### Why some steps need other chains

Most steps move a chain using only that chain's state. Chains are then independent: a sampler runs them anywhere, in any order, and they never exchange anything. Some algorithms instead need values from the other members of a population at every iteration:

| Algorithm | What a member needs from the others | In PyMC today |
|---|---|---|
| Differential-evolution MCMC (ter Braak, 2006) | two other chains' positions, to propose along their difference | `DEMetropolis` |
| Ensemble samplers: stretch moves (Goodman & Weare, 2010), MEADS | the other walkers' positions | none |
| Parallel tempering | a neighbouring chain's state, to swap with it | none |
| Pooled adaptation, such as ChEES | statistics summed over the chains, to tune a shared step size or trajectory length | none |

Run-scoped stop conditions, such as an ESS target, also read every chain. They need none of this: the sampler evaluates them from the draws in storage (see [Stop conditions](#stop-conditions)).

SMC needs every particle at every stage too, but its particles are one run's state, not chains. So it gets a sampler of its own (see [SMC](#smc)).

A step that needs other members is a `PopulationStep` (see [Population steps](#population-steps)), and it has to be aware of the shard of the population it works on:

- **Its `transition` moves a set of members**, not one chain.
- **Its state holds only its shard's members**, plus the values every shard shares: the hyperparameters, such as tempering's temperature ladder, and the group's RNG (see [Population steps](#population-steps)).
- **Whatever needs the whole population goes through `comm`**, such as a sum of weights or another member's position. `comm` also tells the step which shard it is (`comm.rank` out of `comm.size`).
- **Members that propose from each other's positions move in turns.** Moving each member from the others' current positions leaves the joint target invariant. Moving all of them from one snapshot of the others doesn't (see the MEADS row in [Continuous adaptation](#continuous-adaptation-ghmc-meads-and-adaptive-metropolis)). A step whose members are spread over shards moves them in folds, one fold at a time, as emcee's parallel stretch move does with two halves (Foreman-Mackey et al., 2013).

Written this way, the same step runs on one worker, with the whole population in its state, or split across several (see [How `comm` works](#how-comm-works)).

### What PyMC does today

Population steps run in `pymc.sampling.population`, separately from `pm.sample`'s usual path:

- `pm.sample` switches to it when any block is a `PopulationArrayStepShared`, which today means `DEMetropolis` (`pymc/sampling/mcmc.py:1131-1138`). `DEMetropolisZ` proposes from its own chain's history, so it doesn't need it.
- **Each chain's step object is linked to a list of every chain's current point**, and knows its own index (`link_population`, `pymc/step_methods/arraystep.py:154`). `DEMetropolis` reads two other chains' points from it (`pymc/step_methods/metropolis.py:989-991`). So the step knows about the population, but assumes it can read every point directly.
- **All chains advance in lockstep.** With `cores > 1`, it starts one process per chain, whatever `cores` is, and at every iteration sends the whole population to every process and waits for every reply (`pymc/sampling/population.py:179-194` and `282-286`): chains² points per iteration, pickled through pipes.
- **It replaces `pm.sample`'s multiprocess sampler** (`pymc/sampling/mcmc.py:1138`) with its own loop and its own progress bar.
- **Every chain moves from the same snapshot of the others.** The points are replaced only after every chain has stepped (`pymc/sampling/population.py:420-425`). That is the simultaneous update the rule above excludes, and it biases small populations. For `x ~ Normal(0, 1)`, `pm.sample(step=pm.DEMetropolis(), chains=3)` gives a posterior variance between 1.4 and 1.9 over three seeds, with 20,000 draws per chain. With 8 chains it is within 1.2% of 1. A simulation of the same proposal that moves the chains one at a time gets 1.000 with 3 chains.

### DE-MC in the new design

**DE-MC becomes a `PopulationStep`**, and `pymc.sampling.population` goes away. Its members are the run's chains:

- It reads other chains only through `comm`, so it can be sharded. With 8 chains on 4 workers, each worker holds 2 chains, and an iteration moves chains × shards positions instead of chains².
- It moves its members in folds (see the rule above), which removes today's bias.
- It runs under `pm.sample`'s usual samplers, with the same storage, monitors, controls, checkpoints and resume as any step (see [the example](#example-de-mc-as-a-population-step)).

Pooled adaptation, such as ChEES, isn't a population step: its chains stay ordinary chains, and only their adapters use `comm` (see [The canonical loop](#the-canonical-loop)).

### How `comm` works

Population steps follow the SPMD model: every worker runs the **same** `transition` on its own slice of the members. A *collective* is a call where every worker contributes a value, waits until all have arrived, and gets the combined result back. The workers then carry on in parallel.

For example, 6 chains on 3 workers:

```
worker 0 (chains 0–1) ── local work ──► allreduce(g₀) ──┐                ┌──► local work ─► …
worker 1 (chains 2–3) ── local work ───────► allreduce(g₁) ─┤  wait for all; ├──► local work ─► …
worker 2 (chains 4–5) ── local work ──► allreduce(g₂) ──┘  g = g₀+g₁+g₂  └──► local work ─► …
```

So a step is written once, against its shard and `comm`. The same code runs unsharded on one worker, where `comm` is the identity, and sharded across several.

```python
class Comm(ABC):                           # pymc.comm.base; a contract of M0
    @property
    @abstractmethod
    def rank(self) -> int: ...             # this shard
    @property
    @abstractmethod
    def size(self) -> int: ...             # number of shards
    @abstractmethod
    def allreduce(self, x: np.ndarray, op: Literal["sum", "max", "min"] = "sum") -> np.ndarray: ...
    @abstractmethod
    def allgather(self, x: np.ndarray) -> np.ndarray: ...    # concatenated along the member axis, in rank order
```

- **`Comm` is an ABC, defined in M0**, because adapters' `update` and population steps' `transition` take one, so the contracts need its type before any population step exists.
- **`exchange` comes in M6**, once its semantics are designed, for example the pairwise swaps of parallel tempering.
- **`IdentityComm`, and its instance `IDENTITY`, come in M1**, in `pymc.comm.identity`. Every collective returns its input, so it serves chains that don't interact, and a population that runs unsharded.

| Sampler | `Comm` implementation |
|---|---|
| Inline, or any unsharded population | `IDENTITY`, an `IdentityComm`: `allreduce(x) == x` |
| Processes | the controller's pipes for small payloads, shared memory for large ones |
| Threads: the conformance kit's, and a thread-based sampler later | a shared array plus `threading.Barrier` |
| A loop lowered to JAX (later) | `lax.psum` over a named axis |

**Rules**

1. Every shard calls the same collectives in the same order.
2. `comm` is passed as an argument and never stored.
3. Results agree across shard counts up to floating-point rounding. Bitwise agreement would need allgather-then-reduce in a fixed member order; that is an open question.

### Example: DE-MC as a population step

```python
class DEMetropolis(PopulationStep[DEState, LogpBundle, DEParams, DESignals]):
    shardable = True

    def transition(self, state, bundle, comm):
        accepted = np.zeros(len(state.members), dtype=bool)
        for fold in (0, 1):                              # members move in two folds, one at a time
            everyone = comm.allgather(state.position)    # the group's current positions, in member order
            # Every shard draws the same partners from the group's RNG: two from the other fold
            # for each member of this fold
            partners = pick_partners(state.rng, group_size=len(everyone), fold=fold)
            mine = partners[local_rows(state)]           # the rows of this shard's members
            diff = everyone[mine[:, 0]] - everyone[mine[:, 1]]
            # Each moving member draws its noise and its acceptance from its own RNG
            state, acc = metropolis_update(state, bundle, diff, moving=in_fold(state.members, fold))
            accepted |= acc
        return state, {"accepted": accepted}, DESignals(accepted=accepted)
```

- **Partners always come from the fold that isn't moving**, so each member moves from the others' current positions, as the rule above requires.
- **The scaling is a hyperparameter in `state.params`**, shared by every member, so an adapter tunes it as for any step, as `DEMetropolis`'s `tune="scaling"` does today.

### Groups, scheduling and failure

- A **group** is the set of chains of one population run: the chains of a DE-MC run, or a set of chains that share a pooled mass matrix. A population step forms its groups from the run's chains (`PopulationStep.groups`); by default, all of them form one group, as with `DEMetropolis` today. Its starting state is one `PopulationState` holding every member (see [Population steps](#population-steps)).
- **Gang scheduling:** all shards of a group start together, so a collective never waits for a worker that hasn't started yet.
- **Failure domain:** if one shard fails, its whole group fails. Other groups keep running.
- **When to shard:** only when there are fewer groups than workers. Otherwise a batched step on a single worker is cheaper than collectives across processes.

### Consistent cuts

Stopping or checkpointing coupled members requires every shard to stop at the same iteration. The controller uses two phases:

1. **Prepare:** shards in a group meet at every collective, so they are at most one step apart. The controller announces a target iteration `t`.
2. **Apply:** every shard runs until iteration `t`, then saves or stops and acknowledges.

Independent chains need no coordination: each chain stops or checkpoints at its own iteration.

## SMC

### What `sample_smc` does today

- **A separate entry point**, `sample_smc`, with its own arguments, its own kernel base class (`SMC_KERNEL`, which isn't a step method), its own worker processes (`pymc/smc/parallel.py`), its own progress bar (`SMCProgressBarManager`) and its own way of building the result.
- **A "chain" is one independent SMC run, and `draws` is its number of particles.** A run's particles are one array, in one process. Each stage (`update_beta_and_weights`, `resample`, `tune` and `mutate`; `pymc/smc/kernels.py:309-379`) reads the whole array.
- **Runs never communicate, so parallelism is across runs only.** A run is never split across processes: `chains=1` uses one core, however many particles it has.
- **A run ends when beta reaches 1**, after a number of stages that isn't known in advance. It has no checkpoints, so it can't be resumed.
- **Only the final population reaches the result**, as the chain's draws: one draw per particle. The stats of each stage, such as beta and the acceptance rate, go to `sample_stats`, ragged across chains. The log marginal likelihood is set only at the last stage. Earlier populations are dropped.

### Why SMC is a sampler, not a step

Both SMC implementations keep the loop of stages inside the algorithm:

- **`pymc.smc`** runs `while kernel.beta < 1`: `update_beta_and_weights`, then `resample`, `tune` and `mutate` (`pymc/smc/sampling.py:475-486`). The kernel object holds the population.
- **blackjax** provides one step, `(rng_key, state) -> (state, info)`, which resamples, mutates, reweights and moves the tempering parameter forward. The user writes the loop around it. Its inner-kernel tuning (`inner_kernel_tuning`) wraps that step; there is no separate warmup.

Neither has a warmup phase, adapters outside the kernel, or one draw per iteration. Running SMC as a `Step` would need an exception in four generic places:

- **The schedule:** `tune` means nothing for SMC, so the default schedule would have to drop it, and the design never silently ignores an argument.
- **Adaptation:** β isn't a tuning parameter. It changes the target, so every stage but the last samples another distribution. As an adapter, it would make the whole run warmup.
- **The output:** no draws for many stages, then `draws` draws from one iteration.
- **Initialization:** `draws` positions per chain instead of one.

As a sampler, all four are `SMCSampler`'s own business, and everything else is shared: `prepare`, the recorders, storage, monitors, the controls and the worker processes.

| | Today's `sample_smc` | `SMCSampler` |
|---|---|---|
| Entry point | `sample_smc` | `pm.sample(sampler=SMCSampler(...))`; `sample_smc` becomes a wrapper |
| A chain | one SMC run, with `draws` particles | the same |
| One iteration | one stage | the same, in a phase that stores no draws |
| The end | `while beta < 1` | the same, bounded by `max_stages` |
| Parallelism | its own worker processes, one per run | `ProcessRunner`'s worker pool, one worker per run |
| Progress | its own bar, showing beta | the common monitor events, with beta as a monitored stat |
| Stopping and resuming | neither | at every stage: the checkpoint holds the population |
| The posterior | the final population | the same, as the chain's draws |
| Per-stage stats | `sample_stats`, ragged across chains | in the checkpoint; `sample_smc` copies them to `sample_stats`, as today |

### `SMCSampler`

```python
@dataclass(frozen=True)
class SMCState(StepState[SMCParams]):          # one chain: one SMC run
    # position: (particles, ndim), in bundle.space; iteration: the stage
    # params: the mutation kernel's tuned values, such as MH's proposal covariance and number of steps
    beta: float = 0.0
    log_weights: np.ndarray | None = None       # (particles,)
    loglik: np.ndarray | None = None            # (particles,), derived from the position: None until computed
    logprior: np.ndarray | None = None          # the same
    log_marginal_likelihood: float = 0.0        # summed over the stages


@dataclass(frozen=True, kw_only=True)
class SMCCheckpoint(ChainCheckpoint):
    state: SMCState                             # the whole population, until the chain ends
    stage_stats: Mapping[str, np.ndarray]       # one value per stage so far: beta, the acceptance rate, ...


@dataclass(frozen=True, kw_only=True)
class SMCRunSpec(RunSpec):
    kernel: SMCKernel
    threshold: float
    states: Mapping[int, SMCState]              # chain → its starting population
    checkpoint: Checkpoint[SMCCheckpoint] | None = None


class SMCKernel(ABC):                           # replaces SMC_KERNEL; IMH and MH subclass it
    stats: ClassVar[Mapping[str, Stat]]         # per stage, such as the acceptance rate
    def default_params(self, state: SMCState, bundle: TemperedBundle) -> SMCParams: ...
    def tune(self, state: SMCState) -> SMCState: ...          # from the resampled population
    def mutate(self, state: SMCState, bundle: TemperedBundle) -> tuple[SMCState, Stats]: ...   # uses state.rng


class SMCSampler(Sampler[SMCRunSpec, SMCCheckpoint]):
    name = "smc"
    capabilities = SamplerCapabilities(
        controls=frozenset({"pause", "resume", "stop", "cancel", "checkpoint"}),   # its runner's, in fact
        progress="per_chunk",                   # at most one event per stage
        streaming_output=True,                  # each chain's draws when the chain ends
        live_stats=True,
    )
    accepts = frozenset(
        {
            "draws",                            # particles per chain, as in sample_smc
            "chains",
            "cores",
            "random_seed",
            "model_transform",
            "backend",
            "compile_kwargs",
        }
    )    # no tune
    checkpoint_codec = StructuredCodec(SMCCheckpoint, format="pymc-smc/1")

    def __init__(
        self,
        kernel: SMCKernel = IMH(),
        *,
        threshold: float = 0.5,                 # the ESS fraction each stage keeps, which sets the next beta
        max_stages: int = ...,                  # the bound of the stages phase
        start: Sequence[Mapping[str, np.ndarray]] | None = None,   # sample_smc's start=: each chain's particles
        runner: Runner | None = None,           # None → for_run chooses one from cores and chains
    ): ...

    def setup(self, model, request) -> SMCRunSpec: ...
    def record(self, spec) -> Encoded: ...      # adds the kernel, the threshold and the starting populations
    def resume(self, model, checkpoint) -> SMCRunSpec: ...
    def start(self, spec, storage, monitor) -> RunHandle: ...   # one run_smc_chain per chain

    def default_chains(self, cores):            # sample_smc's default: cores is every CPU
        return max(2, cores or runner_cores(self.runner) or os.cpu_count() or 1)


def run_smc_chain(kernel, bundle, schedule, threshold, recorder, start: SMCCheckpoint
                  ) -> Generator[SMCCheckpoint, None, None]:
    stages, sample = schedule                    # built by setup: "stages" stores no draws; "sample" is the population
    if start.boundary == "end":
        return                                   # resuming a chain that had already ended
    state = with_log_densities(start.state, bundle)   # loglik and logprior; again on resume, for the rebuilt bundle
    progress, stage_stats = start.progress, start.stage_stats   # {} for a fresh chain
    lap = stopwatch()
    if start.boundary != "phase_end":            # the stages hadn't ended yet
        while state.beta < 1 and not stages.phase.until.done(progress, run=None):
            state = reweight(state, threshold)   # the next beta, by bisection on the ESS; adds to the evidence
            state = kernel.tune(resample(state)) # resampled with state.rng
            state, stats = kernel.mutate(state, bundle)
            progress = progress.advance(lap())
            stage_stats = append_stage(stage_stats, {**stats, "beta": state.beta})
            point = SMCCheckpoint(progress=progress, state=state, stage_stats=stage_stats)
            recorder.record(stages.phase, point, stats)    # progress and stats; this phase stores no draws
            yield point                          # a control point: pause, stop, checkpoint
            lap()
        recorder.checkpoint(
            SMCCheckpoint(progress=progress, state=state, stage_stats=stage_stats, boundary="phase_end")
        )
    # The final population becomes the chain's draws: one iteration of the sample phase per particle
    recorder.record_draws(population_draws(state, sample.phase, chain=recorder.chains[0]))
    recorder.checkpoint(SMCCheckpoint(
        progress=PhaseProgress(phase_idx=1, iteration=len(state.position)),
        state=state.replace(position=None, log_weights=None, loglik=None, logprior=None),   # now in the draws
        stage_stats=stage_stats,                 # kept: the result reads them from here
        boundary="end",
    ))
```

- **One chain is one SMC run, and `draws` is its number of particles**, as in `sample_smc`. Runs never communicate.
- **`setup` builds the schedule itself**, from two phases: `Phase("stages", until=Iterations(max_stages), record=False)` and `Phase("sample", until=Iterations(draws), warmup=False)`.
  - So every run still produces one draw per iteration (see [What every run produces](#what-every-run-produces)): the stages store none, and the sample phase has one iteration per particle.
  - Storage allocates `draws` per chain, as for any run.
  - A chain that reaches `max_stages` before β = 1 ends unfinished, and the run report warns (see [Termination](#termination)).
- **Initialization goes through `prepare`**, with `per_chain=draws`, so each chain gets its own population from `PriorDraw()`. `SMCSampler` has no `init` setting, because tempering assumes the particles come from the prior (see [The root](#the-root-todays-initial-point)). `start=` takes populations from the user instead, as `sample_smc` does today.
- **The final population becomes the chain's draws**, as today. Their stats are empty, since SMC's stats belong to its stages.
- **The per-stage stats are kept in the checkpoint**, such as beta and the acceptance rate, one value per stage, next to the state's log marginal likelihood.
  - So they are as durable as the population, and a resume restores them with it, bitwise. A chain's stages never need to be stored as draws.
  - They cost little: each checkpoint rewrites a few values per stage, at most `max_stages` of them.
  - The end checkpoint drops the population, which is now the draws, but keeps the stats. Storage keeps each chain's latest checkpoint in the result (see [Storage](#storage)), so every SMC run's result holds them, whatever started it.
  - `sample_smc` copies them from the end checkpoints into `sample_stats`, with today's names and layout, and sets the log marginal likelihood at the last stage, as today.
- **Until then, the population is kept in the checkpoint**, as part of the chain's state, with everything else the sampler needs to go on, such as beta and the RNG. A resume only reads the checkpoint, so it is bitwise, and it never depends on the stored draws.
- **This writes the population again at every checkpoint.** Storage keeps only the latest checkpoint, so the cost is the write, not what is stored. Keeping the population in the stored draws instead wouldn't write less, since every checkpoint closes the open batch first. It would also need the unconstrained positions, which postprocessing drops, and it would need the population and the checkpoint written together, so that a crash between the two writes can't leave them out of step.
- **A finished run can't be extended.** Its draws are its last population, so more draws would mean another run. `SMCSampler` doesn't implement `extend`.
- **Its chains run on PyMC's runners**, as `StepSampler`'s do: inline, or in worker processes when `cores > 1` and `chains > 1`, by the rule of `default_runner`, unless it is given a runner (see [PyMC's samplers and runners in v1](#pymcs-samplers-and-runners-in-v1)). A runner drives any per-chain generator that yields checkpoints: `run_chain` for steps, `run_smc_chain` for SMC. So `pymc/smc/parallel.py` goes away. Its `default_chains` keeps `sample_smc`'s defaults.
- **`SMCKernel` replaces `SMC_KERNEL`.** Its methods are pure functions of `SMCState`, so every stage can be checkpointed. Reweighting and resampling stay shared, as they are in `SMC_KERNEL`'s base class today. A user's own `SMC_KERNEL` subclass runs through `LegacySMCKernel`, which records it with pickle, as `LegacyStep` does, so resuming such a run needs the storage's opt-in (see [Serialization, checkpoints and resume](#serialization-checkpoints-and-resume)).
- **`sample_smc` becomes a thin wrapper:** `pm.sample(draws, sampler=SMCSampler(kernel(...), start=start), chains=chains, cores=cores, ...)`, with today's arguments and defaults. It also lays out the per-stage stats in `sample_stats`, as above.
- **Left for later:**
  - splitting one run's particles across workers, which would need collectives over the particles, as a population step's members have;
  - a mutation kernel built from a PyMC `Step`.

## Lowering the loop to an accelerated language (future)

The design allows the canonical loop to run in JAX or numba, provided three conditions hold:

1. **The randomness is passed in explicitly.** The design doesn't do this yet.
   - Each step's state holds an `np.random.Generator`, which `transition` advances in place, and a step's compiled graphs can hold random-generator variables of their own, which `init` reseeds (see [RNG and ownership](#rng-and-ownership)).
   - For a lowered loop, the generators have to be taken out of the steps and replaced by a key that each transition takes and returns, such as a JAX PRNG key, and the graphs' random variables have to take that key as an input. blackjax's kernels already work this way.
   - This changes each step that is lowered, and nothing else, because everything outside a step's `transition` treats `state.rng` as opaque.
   - Apart from the RNG, the loop already is pure: `transition` returns a new state, and nothing outside the state and the adapter states carries over from one iteration to the next.
2. **The step's `transition` and the adapters can be expressed in the target language.** That holds when `transition` is itself a PyTensor graph, which could then live *in the bundle* as a compiled `step_k` that scans over K steps, or when the step provides a lowered implementation.
3. **Side effects happen only at chunk boundaries:** K compiled steps, then one `RawDraws` per chain back in Python, followed by monitor events and control checks.

This is why `SamplerCapabilities.progress` has a `"per_chunk"` value, and why steps are not allowed to call back into storage or monitors from inside `transition`.

# Open questions

- The names `Step` and `Sampler`, or the alternative `Sampler` and `Executor` (see [Naming: `Step` and `Sampler`](#naming-step-and-sampler-open-for-discussion)).
- The public names of what users pass to `sampler=` and of the two-stage API. `StepSampler`, `SMCSampler`, `InlineRunner`, `ProcessRunner`, `get_sampler`, `setup_sampling` and `PreparedRun` are names in the code. Users could get shorter ones, such as `pm.MCMC(...)` and `pm.SMC(...)`, or the meeting notes' `pm.nuts(target_accept=0.9)`, which would build `StepSampler(step=pm.NUTS(target_accept=0.9))`.
- Where `pm.NUTS`, `pm.Metropolis` and the other public names point once new steps exist: the legacy classes, in `pymc.step_methods.legacy` since M1, until a deprecation, or the new steps. This decides when the switch-over moves the v7 modules up: M4 or M7.
- The Storage and Monitor contracts, to be settled in M3, using the external samplers as the stress test.
- The storages' names: `TraceStorage` for the storage over any trace backend, and whether users see it or only `MemoryStorage` and `ZarrStorage`, with mcbackend passed some other way.
- Where `TraceStorage` keeps the run record and the checkpoints of a run on an mcbackend `Backend`, so that a run on a durable backend such as ClickHouse can be resumed after a crash.
- Whether `ZarrStorage` keeps the stat names that `trace=ZarrTrace()` gives today, prefixed with `sampler_0__` and with an extra `in_warmup`, or uses the default's renames, such as `lp`, `tree_depth` and `n_steps`.
- How workers write to `MemoryStorage`: `NDArray`'s arrays in shared memory, or `worker_writes=False`, with workers sending each closed batch to the controller (see [Storage](#storage)).
- How a library's sampler that brings its own storage or progress display, such as nutpie's storage or blackjax's progress bar, fits `pymc.sample`: whether it rejects `storage=` and `monitor=` or adapts them, how its result still becomes the `DataTree` that `pymc.sample` returns, and which conformance checks then apply.
- Schedules built lazily. Storage is allocated at `begin` for the bound of the whole schedule, which a lazy schedule doesn't know. Either lazy schedules go, or one declares a bound for all its phases.
- How `finalize` trims when chains end a phase at different iterations, as with a wall time per chain, or a run-scoped condition that reaches each chain at its own next control point. It can pad the shorter chains, or the sampler can end the phase at a common iteration, as it does for coupled chains.
- Whether `progressbar` stays as a permanent shorthand, and how long the deprecation period for the other superseded arguments lasts.
- Whether `FileMonitor`'s lines are plain text or JSON.
- How long PyMC reads its older record formats once a newer one exists, for example `pymc/1` checkpoints after `pymc/2`, and whether a step's recorded arguments are migrated when its constructor changes.
- The public/internal split of modules.
- Bitwise reproducibility across shard counts (allgather-then-reduce versus allreduce of partial results).
- How the bar shows SMC's progress. The stages' bound gives it a total, but beta is the real measure, as in today's SMC progress bar. For example, `ProgressEvent` could carry a fraction that a sampler sets, and `SMCSampler` would set it to beta.
- Mixing chain and population steps in one compound (shelved).

## Naming: `Step` and `Sampler` (open for discussion)

The design rests on two abstractions. This section proposes names for them and offers an alternative.

**What they are**

- **`Step`**: one transition of a Markov chain, or of a whole population of chains, as in DE-MC.
  - It consists of configuration plus pure functions; the central one is `transition(state, bundle) -> (state, stats, signals)`.
  - Examples: NUTS, Metropolis, Slice, DE-MC, a wrapped external kernel.
  - It knows nothing about how many iterations it will run, whether it is tuning, processes, storage or progress bars.
- **`Sampler`**: an algorithm with all its settings, which sets up a run and produces its samples. It owns:
  - setup, which turns the model and the arguments into a `RunSpec`;
  - the loop, which runs steps or an external library's algorithm;
  - the schedule of phases and adapters, and the stop conditions;
  - one RNG stream per chain;
  - writing to storage and reporting to monitors.

  Examples: `StepSampler`, which runs PyMC's steps, or a whole loop of its own: `SMCSampler`'s, or an external library's (`NutpieSampler`).
- **`Runner`**: where PyMC's samplers run their chains, and the pause, stop and cancel controls. It knows nothing about steps. Examples: `InlineRunner`, `ProcessRunner`. An external library's sampler is its own runner.

**Why they are separate**

A step is a mathematical object, a Markov kernel, so it can be tested in isolation; that is what the conformance kit does. A sampler is an engineering object: concurrency, I/O and control. Keeping them apart has two consequences:

- Any step runs under any step sampler that supports it.
- Extension authors have a clear choice: write a `Step` for a new transition, or a `Sampler` for an algorithm that runs its own loop (an external library's, a GPU loop). A new place to run PyMC's samplers, such as a cluster, would be a runner.

**Why these names make sense**

1. **They continue PyMC's own vocabulary.** Users already pass `step=pm.NUTS(...)` to `pm.sample`, and the module is called `pymc.step_methods`. The new `Step` is what `step=` has always accepted, now with a formal contract, and it moves with the other settings of the algorithm into `StepSampler(step=...)`.
2. **They continue the vocabulary users already apply to external libraries.** `nuts_sampler="nutpie"` selects "the nutpie sampler", and `sampler="nutpie"` selects the same thing.
3. **They read literally.** A sampler is what produces samples, and `pm.sample` hands the work to a `Sampler`. A step is one move of the chain.
4. **Splitting an algorithm into `init` and `step` functions is familiar from blackjax.**

**What they cost**

- **Clashes with legacy names during migration.** `BlockedStep`, `ArrayStep` and `CompoundStep` already exist in `pymc.step_methods`, and from M1 live in `pymc.step_methods.legacy`. The new types live in new modules, such as `pymc.step_methods.base`, and are imported from `pymc.api`. The new steps live in `pymc.step_methods.v7` until the switch-over (see [Concrete plan and internal milestones](#concrete-plan-and-internal-milestones)). The new compound type also needs a name that doesn't shadow the legacy `CompoundStep` while both exist, for example `GibbsStep`. This document calls it `CompoundStep` for readability.
- **The transition method can't also be called `step`**, or generic code reads `step.step(state, bundle)`. This document calls it `transition`.
- **Elsewhere, "sampler" often means the algorithm**, as in "the NUTS sampler", or emcee's `EnsembleSampler`. Some readers will expect `Sampler` to be the algorithm. Now that a sampler holds all of its algorithm's settings, that reading is mostly right, but one transition of the algorithm is still a `Step`.

**The alternative: `Sampler` for the algorithm, `Executor` for the loop**

- **For:** no clash with legacy step classes; "sampler" matches its common use for the algorithm; "executor" says precisely that it runs work.
- **Against:**
  - `Executor` suggests `concurrent.futures.Executor` and its `submit`/`map` contract, which this isn't.
  - Most PyMC users don't know the word in this sense.
  - It breaks continuity with `step=` and `nuts_sampler=`.

Other libraries use `Kernel` or `TransitionKernel` for the algorithm (numpyro, TensorFlow Probability) and a runner for the loop (numpyro's `MCMC`).

The runners already take part of this alternative: they are where the loop runs, as an executor would be, under a name that doesn't suggest `concurrent.futures`.

| Concept | Proposed | Alternative |
|---|---|---|
| One transition | `Step` | `Sampler` |
| Its state | `StepState` | `SamplerState` |
| Its transition method | `transition` | `step` |
| A population transition | `PopulationStep` | `PopulationSampler` |
| Gibbs composition of blocks | `CompoundStep` (or `GibbsStep`) | `CompoundSampler` |
| An algorithm with its settings, and its loop | `Sampler` | `Executor` |
| Its declared capabilities | `SamplerCapabilities` | `ExecutorCapabilities` |
| PyMC's samplers | `StepSampler`, `SMCSampler` | `StepExecutor`, `SMCExecutor` |
| Where PyMC's samplers run their chains | `InlineRunner`, `ProcessRunner` | the same |
| Loops that carry their own algorithm | `NutpieSampler` | `NutpieExecutor` |
| `pymc.sample` arguments | `sampler=` (new); `step=` deprecated, moving into `StepSampler(step=...)` | `step=` (existing, now taking a `Sampler`), `executor=` (new) |
| Entry-point groups | `pymc.steps`, `pymc.adapters`, `pymc.samplers` | `pymc.samplers`, `pymc.adapters`, `pymc.executors` |
