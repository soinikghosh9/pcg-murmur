@echo off
rem Full pipeline, one GPU job at a time. Every stage skips finished units, so re-running resumes.
cd /d %~dp0
if exist runs\ALL_DONE exit /b 0
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set L=runs\run_all.log
echo ==== start %DATE% %TIME% >> %L%
py meta_baseline.py >> %L% 2>&1 || goto fail
py run.py cnn >> %L% 2>&1 || goto fail
py run.py tcn >> %L% 2>&1 || goto fail
py run.py fusion >> %L% 2>&1 || goto fail
py -m pcgm.ldm >> %L% 2>&1 || goto fail
py run.py cnn_syn >> %L% 2>&1 || goto fail
py run.py cnn_realmix >> %L% 2>&1 || goto fail
py synth_fidelity.py >> %L% 2>&1 || goto fail
py bench_latency.py >> %L% 2>&1 || goto fail
py report.py >> %L% 2>&1 || goto fail
py run.py ast >> %L% 2>&1 || goto fail
py report.py >> %L% 2>&1 || goto fail
echo done > runs\ALL_DONE
echo ==== all done %DATE% %TIME% >> %L%
exit /b 0
:fail
echo ==== FAILED %DATE% %TIME% >> %L%
exit /b 1
