# concinnity-testing

Test scaffolding shared by the workspace, as a dev-dependency only.

- `TempTree`, `write_into`: test files under a self-deleting directory.
- `fixtures`: synthetic PNG, GLB and WAV bytes.
- `own_process`, `TempCwd`: claim process-global state for one test.
- `forbid_windows`: panic on a stray windowed run instead of hanging.
- `shared_cache_dir`: a cache kept between runs.
- `source`: read workspace sources for guard tests.
