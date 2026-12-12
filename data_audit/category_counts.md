# Category counts: argilla/apigen-function-calling (109,402 rows)

| category | Synth-APIGen | xLAM-60k | total |
|---|---:|---:|---:|
| simple | 5,772 (11.7%) | 8,023 (13.4%) | 13,795 (12.6%) |
| multiple | 13,321 (27.0%) | 20,438 (34.1%) | 33,759 (30.9%) |
| parallel | 7,222 (14.6%) | 7,387 (12.3%) | 14,609 (13.4%) |
| parallel_same_tool | 17,082 (34.6%) | 3,704 (6.2%) | 20,786 (19.0%) |
| parallel_multiple | 0 (0.0%) | 20,448 (34.1%) | 20,448 (18.7%) |
| irrelevance | 1,964 (4.0%) | 0 (0.0%) | 1,964 (1.8%) |
| no_tools_given | 2,068 (4.2%) | 0 (0.0%) | 2,068 (1.9%) |
| missing_params | 1,968 (4.0%) | 0 (0.0%) | 1,968 (1.8%) |
| invalid | 5 (0.0%) | 0 (0.0%) | 5 (0.0%) |
| **total** | 49,402 | 60,000 | 109,402 |

Calls per multi-call answer (5 = 5 or more): 2: 46,342, 3: 7,565, 4: 1,438, 5: 498

## Notes
- Source: argilla/apigen-function-calling (CC-BY-4.0, not gated), downloaded 2026-11-13; counts use each row's
  reference answer and tool list, not teacher labels.
- xLAM-60k has no no-call examples, so a student trained only on xLAM requests never sees an irrelevance case.
- Synth-APIGen adds no parallel_multiple rows and is dominated by parallel_same_tool, so going from 60k to 109k
  changes the category mix as well as the amount of data.
- The two sources use different tool formats (xLAM flat, Synth-APIGen OpenAI-style); normalize before mixing.
