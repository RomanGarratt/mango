# Mango

Mango is a Cozmo, the small tracked robot from Anki, a company that closed in 2019. This is the mind I gave him: he
wanders, notices when he is picked up, knows who he is talking to, and answers in the voice of an older
British gentleman whose ego is far bigger than his body.

He runs from a PC over Wi-Fi. With the default setup nothing he sees or hears leaves that PC.

> "I am not a handbag, Boss."

## What he does

- **Wanders on his own**, looks around, and mutters. Every reaction line is used once before any repeats.
- **Reacts at once** to being lifted, bumped, tipped over or put on his charger. Those reactions never wait
  for a language model.
- **Talks.** Say his name, then keep chatting. Speech recognition, the language model and the voice run
  locally.
- **Knows people.** He takes orders only from his owner and remembers what he was told about others. Recognising
  faces through his small camera is unreliable so far.
- **Guards the desk** against any drink without a coaster.
- **Can be driven** with a PlayStation controller or a keyboard.

## The problem worth reading about: he kept driving off the desk

Cozmo has one cliff sensor, under his front, so he cannot see an edge behind him. After he nearly went off
my desk three times I had every backwards move looked at. Backing away from an edge, getting unstuck, fidgeting and me pulling the stick back were all
blind.

`mango/edge.py` now stands between every command and the wheels:

- He may reverse only over ground he has just driven forward across in a straight line, minus 20 mm.
- After a turn, a lift or a fresh start that known ground is zero, so he turns around instead.
- When he meets an edge he turns by measured heading, because his treads slip and a timed turn left him
  facing the same edge.
- The robot's own stop at an edge is switched on again every three seconds, so it cannot quietly lapse.

`tests/desk.py` runs his real roaming code on a simulated desk, with random blind reverses thrown in. Ten
runs of 30 simulated minutes each:

| | Edges met | Falls |
|---|---|---|
| Without the guard | 337 | 137 |
| With the guard | 675 | 0 |

It is a simulation with a simple model of slipping treads, and the real desk disagrees: with the guard on, the
real Mango still goes over the edge sometimes, and the guard often refuses to let me back him up. So the
simulation is too kind to him and the guard is too strict in the wrong places. That is what I am working on
next. Run it yourself with
`python -m tests.desk 30 1`.

## How the parts fit

| File | Job |
|---|---|
| `mind.py` | Senses, instant reactions, wandering. Decides who has the wheels. |
| `edge.py` | The only way to the wheels. |
| `brain.py` | What he says, plus one move from a fixed list. The model never controls a motor. If the bigger model fails, a smaller one answers. |
| `ears.py`, `voiceid.py` | Hears speech and tells his owner's voice from anyone else's. |
| `eyes.py` | Faces, objects and drinks. |
| `memory.py` | People and moments, in one local file. |
| `tts.py` | His voice. |
| `control.py` | A control API on `127.0.0.1`. A driving command lasts half a second, so a dropped connection stops him. |
| `app.py` | Puts it together, with the controller and keyboard. |

## Run it

You need a Cozmo, a Windows PC with Wi-Fi, Python 3.12 or newer, and [Ollama](https://ollama.com).

```powershell
py -3 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python get_models.py
ollama pull qwen3:8b
ollama pull qwen3:4b
$env:MANGO_OWNER = "your name"
.venv\Scripts\python -m mango
```

Before the last line, take him off the charger, lift his arms once, and join the Wi-Fi network shown on his
face. The keys are listed when he starts. Your PC needs a second network connection if you want it online at
the same time.

| Setting | Meaning |
|---|---|
| `MANGO_OWNER` | The one person he takes orders from |
| `MANGO_MIC` | Part of your microphone's name, if the default one is wrong |
| `MANGO_HOME` | Where models and memory live. The default is `.mango` in your user folder |
| `OLLAMA_URL` | Where Ollama listens |
| `ANTHROPIC_API_KEY` | Optional. Claude Haiku answers first and the local models become the backup. What is said to him, and what he remembers about people, is then sent to Anthropic |

## Privacy

- A face is stored as 128 numbers and a voice as 256, never as a photo or a recording. Those numbers can
  still identify a person, so ask people before you introduce them.
- Only people his owner introduces are remembered. Forgetting someone removes their face, notes and moments.

## Known problems

- He can still fall off a desk. Stay close to him.
- Reversing is blocked more often than it should be.
- Face recognition often fails on the real robot.
- His voice and his replies lag.

## What is tested

The tests cover the desk, the backup brain, the fixed list of moves, memory, and the driving time limit.
They use a pretend robot. This packaged version was reorganised from the scripts that run him at home and
has not itself been run on the robot yet.

## How this was built

Mango's character, what he may and may not do, and the calls on what felt right are mine (Roman Garratt), tuned
by living with him on my desk. AI coding agents wrote the code and tests under my direction.

He is built on [PyCozmo](https://github.com/zayfod/pycozmo). Cozmo is a trademark of its owner, and this
project is not connected to them.

## License

MIT, see `LICENSE`. The models that `get_models.py` downloads have their own licenses.
