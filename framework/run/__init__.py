"""framework/run: the Runner, the Run record, the evidence manifest, snapshots (fw_pattern_1020.md §3.3, §3.7).

    from framework.run import runner, fixture, tasks, entries
    task = tasks.resolve(TASK_KEY)                  # a task directory name or its task_key
    fx = fixture.make(task, {"A": entries.resolve("oracle"), "B": entries.resolve("oracle")})
    runs = runner.Runner(backend).run(fx)
"""
