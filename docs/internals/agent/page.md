# What the page shows

The page folds `agent` feed events in `apps/web/src/state/agent.ts`, keyed by
prompt and revision. Steps name files and asset types only: the page never shows
a brief, the outline, the system text, the plan's JSON or any `.jsonl` text.

| Part                 | Component                            | State                         |
| -------------------- | ------------------------------------ | ----------------------------- |
| A run                | `RunSection.tsx`, `RunMessage.tsx`   | `state/agent.ts`              |
| Its agents, live     | `CrewView.tsx`, `TaskLines.tsx`      | `state/crew.ts`               |
| A question           | `AskPanel.tsx`                       | `state/agent.ts`              |
| How it ended         | `RunEnded.tsx`, `Reply.tsx`          | `state/agent.ts`              |
| The header's mark    | `AppStatus.tsx`                      | `state/signal.ts`             |
| The prompt bar       | `PromptDock.tsx`, `AgentPicker.tsx`  | `state/drafts.ts`             |
| The sidebar          | `AppList.tsx`                        | `state/expanded.ts`           |
| The machine's panel  | `HostMenu.tsx`, `HostPanel.tsx`      |                               |
| Home                 | `HomeView.tsx`                       | `state/apps.ts`               |
| An application       | `AppView.tsx`, `EarlierRuns.tsx`     | `state/agent.ts` (`ownRunOf`) |
| A new application    | `NewView.tsx`, `Wizard.tsx`          | `state/starters.ts`           |
| Setup                | `SetupDialog.tsx`, `FinishSetup.tsx` | `state/setup.ts`              |
| Motion between these | `run/useMoves.ts`                    | `state/flight.ts`             |

## A run

- **While it runs**, the coordinator's or planner's card stands under the
  prompt's text, with a card branching from it for each running task: its title,
  state, latest two steps and tokens. A card keeps its place while its task runs
  (`seated`). A failed task keeps its card until the rest is planned again.
  Waiting and finished tasks are lines below.
- **A question** from any agent is asked over the cards, and `agent/answer`
  names the asking task by `task`.
- **Stop** takes Send's place in the prompt bar. For a moment after the swap
  neither takes a press, which may have been meant for the other.
- **Once it has ended**, the run's `summary` is shown as the agents wrote it
  (`replyOf`), then one line with the files changed and the time. A failure is
  said in plain words (`failureText`), with Try again; what the server said of
  it is under Details, with the problems noted elsewhere, the tokens and every
  agent that ran. Undo is offered only while it would work, by the run's
  `changed_since`. A prompt that was only answered (`onlyAnswered`) shows the
  reply alone.
- **Dismissing** a run (`agent/dismiss`) is kept with its record. It is then
  only among the earlier ones on its application's page.

The mark by an application's name, in the header and the sidebar, is a ring
while agents work, a "?" for a question, and a "!" for an issue or a failure.
Clicking it brings what it stands for into sight.

## The prompt bar

The bar is on the page it is about, and an application's own sends that
application as the prompt's `app`. It takes text while a prompt runs, but sends
it only after. Its picker has the providers, and the models and options the
picked one offers, each kept in the settings per provider. What is typed and not
sent is kept by folder and by what the bar is about, until it is sent, the
application is gone, or the tab is closed.

## Where a run is shown

- An application's page shows the latest prompt about that application
  (`ownRunOf`), with earlier ones folded above. While another application's
  prompt runs, the bar says so (`answerWait`).
- A prompt for a new application is shown on the page for a new one until its
  plan names the application (`unmadeRunOf`), and then the page goes to the
  application's. One that was only answered reads there as a chat (`Chat.tsx`).
- A prompt whose application was taken away with it, by a Stop or an Undo, stays
  on that application's page until it is closed (`goneRunOf`).
- The home page shows the folder's latest run only when its application is in
  neither the folder nor its archive, so no page has it (`shownRun`). One that
  was done or stopped is not shown there once its Undo would be refused.

## A new application

The page at `/project/<id>/new` offers kinds of application, then modifiers for
the picked kind, from `state/starters.ts`. A modifier is listed there once and
names the kinds it is offered for. Picks write a sentence in the bar, and
letting one go takes its words out (`repicked`). The draft keeps where each
pick's words are (`spans`): typing that changes them makes them the person's own
and lets the modifier go. The prompt is sent with `new` and the kind's label as
`starter`; modifiers reach the agents in the text alone.

The home page of a folder with no application is this page, unless it has a run
to show. When `server/info` says why the server's folder is `unfit` to keep apps
in, the home page asks for another in its place (`FolderNeeded.tsx`).

## Setup

While no provider can run a prompt, a setup dialog opens over the page. It holds
only what is the person's own and not a project's: getting a provider ready, and
optionally downloading the shader compiler. One ready provider is enough.

It waits until the settings, `agent/status` and `server/info` are all read, so
it never opens on a guess. Escape and clicks outside do not close it (`Modal`'s
`sticky`). Once closed, it leaves a Finish setup card on the home page and opens
again at a later start with no provider ready. "Don't show this again" sets the
hidden setting `setup_hidden`, which stops both. Settings can always run it
again.
