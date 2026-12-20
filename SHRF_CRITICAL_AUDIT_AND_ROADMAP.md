# SHRF: критический аудит и дорожная карта к архитектуре общего назначения

> Дата аудита: 22 ноября 2026 года.
>
> Цель документа — не рекламировать SHRF и не обещать «сенсацию», а установить, что уже реализовано, где есть дефекты и недоказанные предположения, какие возможности отсутствуют и какие эксперименты должны подтвердить или опровергнуть потенциал архитектуры.
>
> После первичного аудита выполнен большой исправительный проход. Разделы 1–18 сохраняют исходную диагностику и исследовательские ограничения; актуальный статус реализации и проверок приведён в разделе 19.

## 1. Итоговая оценка

**SHRF — содержательный и необычно хорошо формализованный исследовательский прототип causal online-regression memory, но не универсальная замена attention и не готовая основа всех ИИ.** Сильные стороны: общий causal train/decode forward, аддитивные ridge/RFF моменты, bounded recurrent hot state, сохранённые чекпоинты и широкий набор экспериментов. Главные проблемы: ограниченная fixed-capacity ёмкость, конфликт soft path mass с deep one-shot recall, слабый порядок/revision semantics, недоказанный вклад forest в естественный язык, дорогие мелкие FP64 solves, незавершённая persistent memory и отсутствие matched сравнений с современными оптимизированными архитектурами.

Никакой набор патчей не может гарантировать «сенсацию». Реалистичный путь к значимому результату: сначала доказать ненулевой вклад SHRF на естественных и adversarial long-context задачах, затем показать полный quality–memory–latency Pareto против сильных GQA/KDA/FDA/recurrent baselines и только после этого масштабировать. Наиболее вероятная успешная форма — **гетерогенная память**, где SHRF сжимает статистические зависимости, а точный episodic путь сохраняет независимые и обновляемые факты.

Нижеприведённые предложения являются hypotheses/roadmap, а не уже реализованными функциями. Числа и метрики из репозитория относятся к их исходным малым конфигурациям и не должны объединяться в несуществующую единую обученную систему.

## 2. Идея проекта

SHRF (Shrinkage Heap Regression Forest) — каузальный слой памяти для декодеров. Проекции скрытых состояний образуют ключи и значения; мягкая маршрутизация распределяет наблюдения по ограниченному beam путей в фиксированных деревьях. Узлы накапливают аддитивные моменты ridge-регрессий. Чтение комбинирует предсказания на пути, использует иерархическое shrinkage-сглаживание и опциональную нелинейную random-feature коррекцию. Предыдущий ключ связывается со следующим значением, поэтому чтение токена не видит его собственную запись.

Параллельное обучение строит каузальные префиксы через segmented scans; рекуррентный inference обновляет то же состояние по одному токену. Консолидация ограничивает число активных nonlinear sketch-слотов, а SQLite tape может сохранить исходные проецированные наблюдения для последующего восстановления. Combined decoder добавляет локальный каузальный mixer и learned gates. Rust backend реализует CPU recurrent decoder, но не заменяет все возможности PyTorch-пути.

Главная исследовательская гипотеза: ограниченное состояние с вычислением, не зависящим от числа уже обработанных токенов, может дать полезную дальнюю память без полного KV-cache. Это гипотеза, а не доказанная универсальная замена attention.

## 3. Метод и границы аудита

Аудит объединяет независимые проверки:

1. математической формализации и информационной ёмкости;
2. PyTorch-ядра и parity training/inference;
3. консолидации, decay и SQLite-архива;
4. Rust/C ABI;
5. decoder integration и языкового обучения;
6. 100M/500M training и distillation;
7. reasoning, arithmetic и прикладных экспериментов;
8. всех тестов и воспроизводимости;
9. сырых результатов и корректности сравнений;
10. современных конкурирующих архитектур;
11. packaging и open-source adoption;
12. независимого red-team анализа.

Находки следует разделять на **подтверждённые дефекты**, **конструктивные ограничения**, **недостающие доказательства** и **предложения**. Наличие рекомендации не означает, что её эффект уже проверен.

## 4. Фундаментальные ограничения математической модели

Это не обязательно программные баги: они следуют из самой выбранной конструкции и поэтому важнее локальных исправлений.

### 4.1. Fixed-capacity regression не является точным ассоциативным хранилищем

В одном листе предсказание принадлежит классу ridge-регрессии по affine-признакам и не более чем `m` random-features. При числе разнородных наблюдений больше размерности feature map произвольные значения нельзя гарантированно восстановить точно; положительный ridge дополнительно исключает гарантию интерполяции. Новая запись может изменить предсказания для старых запросов, а одинаковые ключи с разными значениями неразличимы.

**Следствие:** SHRF нельзя позиционировать как универсальную exact associative память только на основании synthetic needle. Либо цель — lossy semantic/statistical memory, либо необходим отдельный episodic/associative путь с ростом точного хранилища. Источники: `docs/FORMALIZATION.md:63-81,131-135`, `shrf/sketch.py`.

### 4.2. Глубина, выбранная под контекст, возвращает линейное состояние

При `D = Θ(log T_max)` полный heap содержит `2^(D+1) = Θ(T_max)` узлов на дерево. Вычисление одного recurrent token посещает `Θ(BD)` узлов, но allocated state и split-параметры уже линейны по максимальному контексту. Формула постоянного относительно elapsed time состояния верна для **заранее фиксированной** конфигурации; одновременно это означает ограниченную и потерьную ёмкость.

**Что исправить в claims:** всегда указывать `T_max`, `D`, число физически выделенных узлов, split weights, sketch slots, archive и качество при той же ёмкости. Нельзя сравнивать только resident moments с полным KV-cache и исключать остальные компоненты. Источники: `docs/COMPLEXITY.md`, `docs/FORMALIZATION.md:121-129`.

### 4.3. Soft path mass конфликтует с one-shot памятью на глубине

Путь к листу имеет массу `π_u = ∏ p_j`. При неопределённой маршрутизации `p_j≈1/2` получаем `π_u=2^-D`. Одна запись в лист накапливает массу не выше `π_u`, а её иерархический вклад снова умножается на `π_u`. При shrinkage `λ=n/(n+κ)` leaf-specific вклад может убывать примерно как `2^-2D`.

Фиксированный `ridge` при этом очень велик относительно моментов глубокого листа. Доводить routing до почти hard — не универсальное решение: насыщенные sigmoid и дискретный top-beam ухудшают обучение альтернативных маршрутов.

**Необходимый эксперимент:** одна уникальная запись на лист при разных `D`, temperature, shrinkage и ridge; измерять именно вклад листа и градиенты, а не только общий output. Возможные направления: разделить нормализованную запись и ансамблевое чтение, масштабировать регуляризацию по уровню, хранить effective sample size и пересмотреть shrinkage.

### 4.4. Shrinkage — heuristic, а не калиброванный Bayesian posterior

Текущая оценка child-parent variance строится из коррелированных вложенных выборок и включает sampling noise. Большая случайная разница средних у малого child может парадоксально увеличить доверие к шумному отклонению. Soft mass используется как число наблюдений, хотя её масштаб меняет ridge/shrinkage без изменения эмпирического распределения. Scalar `λ` одинаково сжимает разные коэффициенты; query leverage и routing uncertainty не учитываются. Для leaf читается joint affine+sketch fit, но residual variance берётся из affine-only модели.

**Необходимо:** хранить `Σw²`, исследовать `n_eff=(Σw)²/Σw²`, cross-fitted оценку between-node variance, query-dependent uncertainty и coefficient-wise shrinkage. Это исследовательские гипотезы, которые нужно проверять calibration/OOD тестами. Источники: `docs/FORMALIZATION.md:83-97`, `shrf/stats.py`.

### 4.5. Аддитивные моменты не сохраняют общий порядок и exact recency

При `decay=1` перестановка записей с теми же ключами, значениями и весами не меняет состояние. Successor binding и конечный contextual FIR кодируют лишь ограниченные локальные переходы. Нет конструктивной гарантии операций «последнее значение для ключа», «первое/второе вхождение», произвольной позиционной selection и точного ordered span recall.

**Необходимы:** timestamp/position tags, отдельный latest-value канал, temporal/multiscale features и tests на repeated-key update. Стекирование слоёв может неявно помочь, но это должно быть доказано экспериментами.

### 4.6. Единый value projection ограничивает ранг всего forest output

Все деревья разделяют `W_v`, их предсказания усредняются до одного `q`-мерного значения и лишь затем проходят `W_o`. Поэтому увеличение числа деревьев не увеличивает суммарную value width, как независимые heads; ранг линейного пути ограничен `q`. Для широких декодеров это сильный bottleneck.

**Проверить:** независимые `W_v` по деревьям, concatenation вместо mean, tree-specific output projections и совместное масштабирование `q` с `d_model`; сравнения при равных параметрах/FLOPs. Источник: `shrf/layer.py:41-45`.

### 4.7. Beam fallback структурный, но не гарантирует качество

Если ветвь выпала из top-beam на раннем уровне, более глубокое чтение её не восстановит. Выбор зависит от path mass, а не от expected regression/retrieval gain. Ancestor prediction предотвращает undefined output, но не даёт error bound, монотонности качества или гарантии recall.

**Проверить:** value-aware routing, adaptive beam, несколько route hypotheses, фактический soft split gain `RSS_parent-RSS_left-RSS_right`, долю недоступных и недообученных ветвей. Источники: `shrf/routing.py`, `docs/FORMALIZATION.md:20-43`.

### 4.8. Один exponential decay несовместим с произвольно долгим сохранением важных фактов

При `decay=0.999` вклад записи возраста 100000 умножается примерно на `3.7e-44`. Forgetting полезен для адаптации, но глобальный decay уничтожает редкие старые факты независимо от важности. Powered write gate этого не решает.

**Направления:** fast/slow moments, per-record adaptive retention, защита редких фактов, segment/multiscale summaries и явное разделение adaptive и persistent memory.

### 4.9. Холодная лента не является самостоятельным retrieval engine

Tape линейно растёт, а recovery требует leaf/tree/time hints. `recover_prediction` — локальный ridge refit, не полное иерархическое чтение и не learned content-based retrieval. Если для качества понадобится внешний индекс, его память, I/O и задержку необходимо включить в сравнение с attention.

### 4.10. Численная устойчивость ограничена raw-moment representation

Вычисления `G-AAᵀ/n` и `F-bbᵀ/n` подвержены catastrophic cancellation. FP64 во время solve не восстанавливает биты, уже потерянные при FP32-накоплении. Clamping отрицательного RSS и Cholesky fallback могут скрыть деградацию.

**Направления:** weighted Welford/West-style mergeable updates, периодическое recentering, compensated accumulation, condition counters и диагностика fallback до clamp. Источники: `docs/HARDENING.md`, `shrf/stats.py`.

### 4.11. Training asymptotics не равны практической масштабируемости

Даже при линейном по времени forward большие event tensors, сортировки, scatter/gather, много мелких FP64 solves и полный autograd graph могут сделать обучение дороже оптимизированных attention/linear-attention kernels. `detach_chunks=True` меняет gradient semantics. Нужны profiler и equal-compute сравнения, а не только FLOP formulas.

## 5. Подтверждённые программные ошибки и несоответствия

Severity обозначает приоритет: **P0** — нарушение корректности/durability или блокер исследования; **P1** — серьёзное ограничение качества, масштабирования или эксплуатации; **P2** — важный engineering/validation пробел.

### 5.1. P0 — SQLite и tensor state не образуют атомарный commit

`tape.record()` завершает собственный savepoint до обновления heap/extra/count. Runtime error или OOM может оставить archive впереди состояния, состояние частично обновлённым либо несколько групп `_commit()` применёнными не полностью. Retry способен повторно добавить observations в heap. Источники: `shrf/layer.py:102-117,260-277,331-339`.

**Исправление:** versioned chunk commit protocol: `stream_id`, generation, start/end, state version, staged records, rollback/copy-on-write tensor state и высоководный commit marker. Нужны fault-injection тесты после каждой операции и exactly-once logical recovery.

### 5.2. P0 — checkpoint не обязательно является point-in-time snapshot

`checkpoint_mode="reference"` хранит path/UUID живой изменяемой базы, но не immutable high-watermark. Два restored agents могут писать в один файл и расходиться. Snapshot через `iterdump()` видит uncommitted данные внешней транзакции того же connection и материализует полный SQL dump в памяти. Источники: `shrf/tape.py:64-86`, `tests/test_tape.py:20-31`.

**Исправление:** manifest с generation/high-watermark, immutable snapshot через SQLite backup API или `VACUUM INTO`, запрет/явная семантика внешней транзакции и отдельные базы для divergent streams.

### 5.3. P1 — `consolidate()` не проверяет совместимость decay

`forward()` отклоняет несовпадение `state.decay` и `cfg.decay`, а `consolidate()` — нет. State может быть изменён с другой временной семантикой, после чего следующий forward всё равно отклонит его. Источники: `shrf/consolidate.py:26-47`, `shrf/layer.py:287-290`.

**Минимальное исправление:** единая строгая проверка state/config manifest в начале всех операций.

### 5.4. P1 — cold prediction нарушает decay semantics и может молча усекать историю

`consolidate()` применяет decay при восстановлении sketch, а `recover_prediction()` суммирует исходные веса без decay и без `as_of`. Старый факт может «воскреснуть» через cold API. `LIMIT` при `ORDER BY t ASC` выбирает самые ранние строки; результат при этом не помечается как усечённый. Источники: `shrf/layer.py:362-383`, `shrf/consolidate.py:20-22`, `shrf/tape.py:179-207`.

**Исправление:** общий decay-aware read path, явные `exact/latest/earliest` режимы, `truncated`, найденное/полное число записей и диапазон времени; equivalence test против never-evicted FP64 reference.

### 5.5. P1 — state invalidation проверяет слишком мало

Проверяются преимущественно `route_version` и decay. Не проверяются изменения `W_k`, `W_v`, sketch, ridge/config, context lags, соответствие tape конкретному layer/stream. `load_state_dict()` не даёт надёжного протокола versioning и не восстанавливает автоматически route epoch. Сообщение предлагает «replay archive», но полноценного replay API нет; после изменения projections сохранённые projected observations недостаточны для exact replay. Источники: `shrf/layer.py:55,287-290,351-355`, `shrf/tape.py:49-56`.

**Исправление:** versioned manifest/model fingerprint/config schema/routing epoch/archive epoch и реальный replay engine либо точное документирование невозможности replay.

### 5.6. P1 — eviction не вызывает автоматический cold read

После eviction leaf остаётся только с affine prediction. SQLite на hot path используется для записи, но не для query-driven восстановления. Чтобы прочитать архив, caller должен знать tree/leaf/time и явно вызвать maintenance/recovery. Источники: `shrf/layer.py:188-240`, `shrf/consolidate.py:63-74`.

**Что добавить:** learned/query-aware candidate generation, ограниченный admission budget, refit cache и separate hot/cold recall metrics с включённой задержкой I/O.

### 5.7. P1 — consolidation/recovery не имеют resource bounds

`recover()` использует `fetchall()`, списки decoded arrays, `np.stack`, tensor и GPU copies; каждый повторный eviction/re-admission сканирует историю заново. До этого выполняется полный stable sort leaves и вычисление RSS. Memory/latency пропорциональны всей истории, а не заданному бюджету. Источники: `shrf/tape.py:183-207`, `shrf/consolidate.py:9-23,43-74`.

**Исправление:** streaming aggregation, materialized per-leaf checkpoints + delta tail, incremental maintenance, `topk`, byte/time limits, cancellation и async worker против immutable state version.

### 5.8. P1 — архив растёт линейно и синхронная запись блокирует decode

Даже минимальный default tensor payload составляет порядка 192 байта/token/layer без route rows, SQLite pages, indexes и WAL — около 192 GB на миллиард archived tokens только для одного layer при указанной конфигурации. `record()` синхронно выполняет GPU→CPU copies, finite checks, Python loops и SQLite commit. Источники: `shrf/tape.py:49-56,104-131`, `shrf/layer.py:260-261`.

**Необходимо:** async batched writer с backpressure, quotas/TTL/retention, segment compaction, WAL monitoring и полный bytes/token/p50/p99 benchmark. Decay prediction state не должен автоматически означать физическое удаление данных.

### 5.9. P1 — нет безопасной concurrency-модели

Default SQLite connection ограничен потоком, WAL не убирает single-writer semantics, отсутствует application retry/backoff. Decode и consolidation не разделены блокировкой/version protocol; `extra`, `extra_time`, `leaf_slots` публикуются отдельными присваиваниями, поэтому конкурентный reader может наблюдать несогласованный state. Источники: `shrf/tape.py:31,128-165`, `shrf/consolidate.py:75-77`.

**Исправление:** single-writer queue, отдельные read connections, busy policy и атомарная публикация нового immutable state snapshot под RW lock/version.

### 5.10. P1 — `write_weight=0` не означает неизменный stream

Маска умножает только gate, но masked tokens всё равно увеличивают `count`, меняют `previous_key` и `key_history`, старят decay state и могут установить origins. Padding короткого элемента batch способен изменить его будущие ответы. Текущий тест проверяет auxiliary loss, но не полную state equivalence. Origins берутся из первого входного токена, хотя при `write_lag=1` его write подавлен. Источники: `shrf/layer.py:177-202,260-277,318-337`, `tests/test_layer.py:117-128`.

**Исправление:** разделить `write_weight` и `valid_mask`/clock mask; явно определить padding semantics и фиксировать origin на первой effective write.

### 5.11. P1 — FP32 recurrent accumulation теряет малые записи

При массе порядка `2^24` FP32 ULP равен примерно 2: добавление обычного gate уже может не изменить массу. FP64 factorization не восстанавливает потерянный вклад. Короткие step/prefill parity tests не покрывают этот режим; разные chunk sizes могут дать разные результаты после saturation. Источники: `shrf/layer.py:58-75,102-133,302-313`, `docs/HARDENING.md:47-61`.

**Исправление:** FP64/compensated/segmented accumulators для длинных потоков, saturation telemetry и регрессии за пределами `2^24` обновлений с FP64 reference.

### 5.12. P1/P2 — archive checkpointing имеет unsafe trust boundary

`weights_only=False` при загрузке snapshot допускает execution недоверенного pickle. `_decode()` доверяет metadata BLOB без строгой валидации длины/shape/limits. Archive plaintext не имеет application integrity protection. Для локального trusted experiment это можно документировать, для memory service — нельзя. Источники: `shrf/tape.py:64-69,167-177`.

**Исправление:** non-executable serialization, строгие byte/shape/row limits, OS ACL/encryption и audit/delete политики.

### 5.13. P2 — consolidation внутри training даёт смешанную gradient semantics

Публичный `consolidate()` работает под `no_grad`: новый `extra` отсоединяется, тогда как `heap` может сохранить прежний граф. Следует разрешать maintenance только на detached inference state или явно отсоединять полный state на maintenance boundary; альтернатива — differentiable consolidation. Источники: `shrf/layer.py:263-274,356-359`, `shrf/consolidate.py:67-77`.

### 5.14. P0 — segmented scan теряет малые сегменты из-за глобального `cumsum`

`exclusive_segmented_cumsum` суммирует все сегменты совместно и вычитает глобальный префикс начала сегмента. Алгебраически это верно, численно — нет: большой предыдущий узел/batch/tree поглощает малые приращения последующего сегмента до вычитания. Источник: `shrf/scans.py:17-19,32`.

Подтверждённый пример FP64: `values=[[1e16],[1],[1],[1]]`, `group=[0,0,1,1]`; правильный exclusive prefix последнего элемента второго сегмента равен 1, фактический — 0. Ошибка нарушает parallel/recurrent numerical parity и независимость сегментов, также входит в autograd.

**Исправление:** действительно сегментный associative scan/cumsum с reset на границе, а не глобальный cumsum с последующим вычитанием. Повышение dtype не устраняет дефект. Добавить большой первый сегмент + малый второй и end-to-end parallel/recurrent regression.

### 5.15. P2 — `load_balance_weight=NaN/Inf` принимается конфигом

`SHRFConfig.__post_init__` не проверяет этот параметр. При `return_aux=True` можно получить NaN; `Inf` даёт NaN даже при нулевом balance через `inf*0`. Источники: `shrf/config.py:35-53`, `shrf/layer.py:325,339-341`.

**Исправление:** требовать finite и `load_balance_weight >= 0` на границе конфигурации, тестировать NaN/Inf/negative.

### 5.16. P2 — `min_support<=0` ломает calibration на пустых узлах

При `min_support=0` пустой узел не пропускается, а индекс median становится `-1`, приводя к `IndexError`. Источники: `shrf/routing.py:66-85`, `shrf/layer.py:351-354`.

**Исправление:** валидация integer `min_support>=1` и дополнительный defensive `len(k)==0: continue`.

### 5.17. Подтверждённый smoke audit ядра

Субагент прогнал 24 профильных теста, randomized arithmetic на 20 000 пар и parity-smoke для `write_lag=0/1`, `decay=1/.86`, разных глубин и sketch конфигураций. Обычная причинность и parity на умеренных величинах работают; дефекты выше проявляются при экстремальной динамике, cold recovery и reuse state. Это не заменяет полный test suite и независимое воспроизведение всех experiments.

### 5.18. Недостающие тесты ядра и долговременной памяти

Нужны несколько циклов eviction → append → re-admission для `write_lag∈{0,1}`, `decay∈{1,<1}`, разных batch counts; точное output/moment equivalence вместо проверки только finite; crash matrix; locked/concurrent DB; corrupted BLOB/schema; checkpoint вне транзакции и внутри неё; padding equivalence; 1M/10M/100M archive resource scaling; FP32/FP64 long-count stress; segmented numeric regressions; configuration fuzz/property tests.

## 6. Аудит PyTorch-ядра, Rust и decoder integration

### 6.1. Что реально заменяет attention в полном декодере

`SHRFDecoder` использует embeddings, pre-norm residual blocks, SHRF как sequence mixer, скалярный memory gate, трёхlag local causal FIR, SwiGLU MLP и tied LM head. SHRF занимает только attention slot; это собственная LLaMA-подобная архитектура, а не Hugging Face Llama-compatible модуль. Источники: `shrf/decoder.py:20-30,100`, `shrf/integration.py:34-94`.

Существуют три несовместимые реализации моделей:

- `experiments/model.py` — synthetic decoder с LayerNorm/GELU и отдельным head;
- `experiments/language.py:TinyDecoder` — малые LM с вариантами GQA/SHRF/local/hybrid;
- `shrf/decoder.py:SHRFDecoder` — 100M/500M-путь с фиксированными forest hyperparameters.

Чистые SHRF/local-only варианты attention-free; `hybrid` содержит GQA. Native Rust охватывает forest, но не весь decoder. Эти различия должны быть явными в model cards и API.

### 6.2. P0 для качества — самостоятельный вклад forest в язык не доказан

На сохранённом Python docs eval `shrf_gated=2.687 bpb` против `local_only=2.689`, тогда как pure `shrf=3.751` и `gqa=3.064`. Synthetic needle даёт 100% против 6.2% local-only, но это другая задача. Memory gate умножает только forest и инициализируется маленьким, а local path его обходит: модель может почти выключить SHRF и оставить сильный local LM. Источники: `RESULTS.md:134-156`, `shrf/integration.py:56-60,86-92`.

**Обязательный experiment:** same-checkpoint ablations forest off/local off/gate fixed или open/`W_o=0`, динамика gate по слоям, обучение при равных params и равных FLOPs с отдельно подобранными LR. Если forest полезен только synthetic, разумнее позиционировать его как специализированный retrieval block в гибриде.

### 6.3. P1 — cache не поддерживает beam/speculative/branching

Mutable `SHRFState` не предоставляет clone/fork/reorder/rollback/remove_finished/prefix cache. Для rejected speculative suffix нужно восстановить state, а не просто отбросить logits. Полное копирование всех heaps дорого, undo log отсутствует. Источники: `shrf/layer.py:18-33,102-133,265-277`.

**Добавить единый cache API:** `clone/detach/reorder/append/rollback/save_prefix/restore_prefix/remove_finished/concatenate_batch`. Практичная реализация — copy-on-write base + per-token delta/undo только затронутых node/sketch rows и local истории, синхронизированная с archive epochs.

### 6.4. P1 — hot path плохо соответствует современным GPU

Каждый prefix использует FP64 centering/Cholesky solves, parallel prefill сортирует events, выполняет множество gathers/scatters и по умолчанию сохраняет полный graph между chunks. Маленькие операции не используют tensor cores с эффективностью fused attention/MLP. Измерения одного слоя или сравнение со старой SHRF не показывают end-to-end преимущество. Источники: `shrf/stats.py:36-62`, `shrf/scans.py:22-34`, `shrf/layer.py:212-218,263-275,323-340`.

**Добавить:** fused projections, Triton/CUDA routing и scan kernels, fixed-shape recurrent kernels/CUDA graphs, bucketization вместо полного sort, profiler развёрнутый по операциям, chunk-wise loss/backward. FP32 solves с периодической FP64 коррекцией допустимы только после numerical regression suite.

### 6.5. P1 — отсутствует foundation-scale training infrastructure

В trainer уже есть AMP/GradScaler/gradient accumulation/clipping/block checkpointing, но нет LR warmup/scheduler, DDP/FSDP/tensor parallelism, distributed checkpointing и fused kernels. Block checkpointing не устраняет внутриблочный graph и стоимость FP64 backward. Источник: `experiments/train_100m.py`.

### 6.6. P1 — `context` в generation фактически обрезает длинный prompt

На уровне layer `context` означает chunk size и не обрезает память. Но generation применяет `prompt[-context:]`/`tokenizer.prompt(...)[-context:]`, удаляя начало пользовательского документа. Поэтому 128k/1M layer probes не демонстрируют соответствующий полноценный пользовательский workflow. Источники: `experiments/fable.py:296-299`, `experiments/reasoning.py:208-217`, `shrf/decoder.py:24-25`.

**Исправление:** назвать training chunk `chunk_size`, добавить явный `max_prompt_tokens` с предупреждением и сквозные long-prompt generation tests.

### 6.7. P1/P2 — позиционная информация слабая

Текстовый decoder не имеет position embeddings/RoPE; только image vectors получают learned positions. Local 3-lag mixer и contextual keys дают конечную локальную историю, `count` не подан как feature. Дальний порядок приходится на косвенную рекуррентную динамику. Это не обязательно дефект, но требует order-sensitive eval и, вероятно, temporal/positional addressing. Источники: `shrf/decoder.py:31-37,77-85`.

### 6.8. P2 — GQA baseline не является оптимизированным конкурентом

Cached GQA на каждом шаге заново выполняет `torch.cat` K/V и материализует `repeat_interleave`; нет preallocated/paged cache. Модели сравнивались token-matched, но не parameter/FLOP/latency-matched, с общим LR. Это допустимый sanity baseline, но не доказательство превосходства SHRF. Источники: `experiments/language.py:56-95,169-199`, `RESULTS.md:134-147`.

### 6.9. P2 — архитектуры и checkpoint formats фрагментированы

`SHRFDecoder` жёстко зашивает SHRF config/local rank/gate; checkpoint metadata не сериализует полную конфигурацию. Модель воспроизводится только в сочетании с версией исходников. Нет общего cache/config/HF interface, а три decoder варианта различаются нормами, MLP и tying. Источники: `shrf/decoder.py:14-29`, `experiments/train_100m.py:154-160`.

**Добавить:** versioned dataclass/JSON config с полным state_dict schema, architecture ID и миграциями; `use_cache`, `attention_mask`, `position_ids`, `past_state`, `logits_to_keep` без ложного присваивания неподходящих attention-названий.

### 6.10. P2 — serving API минимален

Уже есть fixed batch и переменная длина prompt, но нет continuous batching, удаления завершённых запросов, настоящего streaming output, полного набора sampling controls/logits processors/stop strings/n-best и session cache serialization. Forward материализует `[B,T,V]` logits для всех позиций, включая cache-only prefill. Источники: `experiments/reasoning.py:208-245`, `shrf/decoder.py:100`.

### 6.11. P2 — обнаружены мелкие, но реальные несоответствия

- `SHRFDecoder` усредняет routing auxiliary loss по слоям, а `TinyDecoder`/synthetic model суммируют: эффективная регуляризация зависит от реализации и глубины. Источники: `shrf/decoder.py:88-100`, `experiments/language.py:141-154`, `experiments/model.py:41-46`.
- `experiments/needle_blocks.py:24-30` принимает factory/config-параметры, но фактически фиксирует 2-layer TinyDecoder с context 128, что мешает расширенным ablations.

### 6.12. Что уже реализовано хорошо

Есть общий causal parallel/recurrent forward, parity tests включая contextual history и полный decoder cache; mixed-precision weights с FP32 accumulators; checkpointing gradients; правильная previous-key→current-value привязка; фиксированный hot state и tied embeddings в LM. Это хороший исследовательский фундамент, которому не хватает системных и качественных доказательств, а не просто «ещё слоёв».

### 6.13. Гибрид как safety path, а не признание неудачи

Если чистый SHRF не проходит exact induction/copy, рациональна архитектура с local mixer в каждом блоке и редкими SHRF retrieval blocks либо редкими sliding-window/small-KV GQA/KDA слоями. Это может дать большую часть памяти/throughput преимущества без требования, чтобы regression memory выполняла все функции attention. Гибрид следует сравнивать отдельно от чистого SHRF и явно описывать остающийся KV/state бюджет.

## 7. Независимый red-team: что доказано и что нет

### 7.1. Доказательная база не соответствует цели универсальной замены

| Сильное утверждение | Что действительно показано |
|---|---|
| SHRF заменяет GQA без потери качества | Нет равных по качеству/вычислениям полноразмерных сравнений. Tiny pure SHRF хуже GQA; gated SHRF почти совпадает с local-only. |
| SHRF превосходит KDA/FDA | В репозитории нет реализаций и экспериментальных сравнений этих архитектур. |
| Полезный контекст 128k/1M/10M | Есть немногочисленные controlled synthetic bindings; 10M присутствует в complexity calculation. Нет естественных multi-fact, multi-hop, revision и order-sensitive результатов. |
| Одинаковое качество при десятикратно меньшем state | Показан storage calculation, а не равное качество и не полная стоимость archive/I/O/batch. |
| Системно быстрее attention | Измерены SHRF против SHRF/PyTorch и один слой, не полный decoder против optimized baselines. |
| Routing/sketch/shrinkage необходимы | Clean synthetic ablations почти насыщены даже без этих компонентов; controlled numeric probes не доказывают end-to-end пользу. |
| Foundation-scale качество | 100M означает параметры, но не достаточный corpus/compute и не matched baseline. Малое обучение не доказывает scaling law. |
| 500M/multimodal | Сохранённый smoke run является диагностикой, а не обученной multimodal моделью. |
| Reasoning благодаря SHRF | Внешний certified arithmetic solver не является learned способностью декодера; templated eval не измеряет общее рассуждение. |
| Persistent agent memory | Есть append-only projected archive и hint-driven refit, но не learned retrieval, crash-safe state protocol и масштабный persistent benchmark. |
| Multimodal/RL/agency | Содержательные доказательства отсутствуют. |

### 7.2. Headline-результаты получены на разных системах

Synthetic recall, natural LM, 100M decoder, 0.512 GB D9 calculation, width-4096 D11 CPU timing и width-512 D8 GPU timing относятся к разным конфигурациям. Не существует одной обученной системы, для которой одновременно показаны footprint, качество, дальний recall и throughput. Эти результаты нельзя мысленно объединять в одну «модель, которая всё это умеет».

Resident state указан на последовательность и умножается на batch/concurrency. FP64 увеличивает соответствующий footprint. Веса, workspace, allocator, archive и I/O должны попадать в полный системный бюджет. На коротком контексте фиксированный heap также может быть больше KV-cache; необходимы кривые break-even, а не только 128k+ точка.

### 7.3. Direct negative systems evidence

Сохранённые tiny LM runs показывают примерно `95k targets/s` у local-only против `5k targets/s` у gated SHRF при практически одинаковом bpb на одном seed. Это не окончательный verdict для оптимизированной архитектуры, но прямое свидетельство, что текущая реализация вычислительно неэкономична для достигнутого языкового качества. Теоретические MFLOPs не отменяют измеренный throughput.

Для D11/B2/E4/32 слоёв recurrent token требует тысячи маленьких ridge systems и сотни joint sketch systems. Их batching возможен, но tensor-core utilization и memory traffic должны измеряться против зрелых fused kernels. До kernel iteration нельзя обещать системное преимущество.

### 7.4. Принципиальный optimization trade-off

Полный BPTT сохраняет credit assignment, но активации и functional state snapshots растут с последовательностью. `detach_chunks=True` ограничивает память, но обрезает именно long-range gradient от будущего чтения к прошлой записи. Поэтому bounded inference state не даёт автоматически bounded и качественное long-memory training.

**Нужны эксперименты:** auxiliary read/write losses, oracle write supervision только как diagnostic, hindsight/credit mechanisms, разные chunk lengths и измерение gradient достигающего записи. Нельзя решить проблему только увеличением `detach_chunks` без оценки long-range качества.

### 7.5. Наиболее защитимая новая гипотеза

Не «один SHRF заменит все механизмы», а **гетерогенная память**:

1. короткий FIR/convolution для local syntax и order;
2. recurrent/delta или редкий attention mixer для state transitions и точного контекста;
3. SHRF для избыточных, статистически сжимаемых зависимостей;
4. versioned exact episodic store для независимых и обновляемых фактов;
5. learned cold index для больших архивов.

SHRF должен зарабатывать место в этой системе через causal ablation и лучший полный quality–memory–latency Pareto frontier. Если простой exact/local/recurrent baseline доминирует, добавление SHRF неоправданно.

### 7.6. Oracle-диагностика перед дорогими улучшениями

Перед разработкой routing нужен **oracle routing upper bound** на малых эпизодах. Если оптимальное назначение в листья не исправляет recall, bottleneck находится в key/value projection или regression basis. Если oracle резко помогает, имеет смысл utility-driven/value-aware routing. Это дешёвый способ не оптимизировать неправильный компонент.

### 7.7. Стоп-критерии для главных направлений

- **SHRF tier:** удалить направление в текущей форме, если zero-SHRF ablation не ухудшает заранее выбранные natural/long-range метрики на нескольких seeds или >95% полезных обращений всё равно требуют exact tier.
- **Utility routing:** если oracle почти не помогает, переключиться на representation/value capacity; если oracle помогает, но learned router не сокращает gap приемлемо на 3+ seeds, остановить этот router.
- **Exact/selective retrieval:** если целевой recall требует почти полного хранения истории и полная система хуже сильного recurrent+retrieval/GQA baseline, не заявлять compact exact memory.
- **Hybrid utility:** отказаться от claim, если physical zero-forest не влияет на метрики с доверительными интервалами, а throughput падает.
- **Kernel co-design:** после двух серьёзных fused/incremental iterations требовать кратное собственное ускорение и конкурентный полный Pareto; иначе прекратить утверждение о практическом compute advantage.
- **Distributed serving:** не масштабировать, если hot snapshots/cold p99 делают стоимость concurrency хуже optimized baseline.
- **Multimodal:** остановить claim, если blind control не хуже, image ablation не меняет ответы или generic visual retrieval доминирует.
- **RL/action memory:** требовать устойчивый return/sample-efficiency прирост на 10 seeds при равных environment interactions и wall-clock учёте.

## 8. Обучение 100M/500M: чекпоинты, данные и масштабирование

### 8.1. Главная ошибка позиционирования — параметры путаются с объёмом обучения

100M действительно содержит около 100,36 млн параметров, но три сохранённых запуска вместе обработали лишь 560 примеров и максимум 143 360 входных токенов, существенно меньше supervised-токенов. Это instruction-tuning-from-scratch pilot, а не качественная pretrained 100M LM. Для 500M рецепт ограничен десятками миллионов входных токенов; сохранённый smoke имеет два optimizer updates, четыре использованные строки и 421 supervised token. Оба smoke inference-ответа неверны. Источники: `docs/SHRF_100M.md`, `docs/DISTILLATION.md`, `results/shrf_100m_*.json`, `results/shrf_500m_vision_smoke.json`.

**Вывод:** артефакты подтверждают размер и работоспособность отдельных training mechanics, но не качество pretrained 100M, обученную 500M или готовность к 1B/7B.

### 8.2. Tokenizer и data pipeline ограничивают качество независимо от SHRF

- 4096-token vocabulary с byte fallback обратим, но неэффективен для русского, кода, редких слов и длинных идентификаторов; context 256/384 дополнительно сокращает доступный горизонт.
- 500M наследует vocabulary маленького пилота вместо оптимизации fertility на новом corpus.
- Длинные примеры фильтруются по символам и токенам, что не просто укорачивает corpus, а смещает mixture против long-form reasoning.
- Assistant-only loss означает, что prompt tokens потребляют forward compute почти без supervised targets; это SFT, а не обычный language-model pretraining.
- Старый Numina importer помещает solution полностью в answer, смешивая derivation/final answer semantics.

Положительное: UTF-8 fallback обратим, vocabulary обучается без validation/test, границы ролей явны, слишком длинные примеры не silently обрезаются в `corpus_100m`, warm-start vocabulary проверяется. Источники: `experiments/reasoning_tokenizer.py`, `reasoning.py:42-58`, `corpus_100m.py:165-168,199-249`, `train_100m.py:192-207`.

**Добавить метрики:** tokens/byte и tokens/word по en/ru/code/math, доля byte fallback, tokens/source, отброшенные примеры по причинам, random Unicode round-trip properties. Для настоящего baseline — новый 32k–50k tokenizer на train-only representative corpus и streaming binary shards.

### 8.3. Split защищён от exact overlap, но не от semantic/template leakage

GSM8K test резервируется заранее, normalized exact prompts удаляются глобально; teacher не запрашивает test; MBPP ограничен train IDs; ChartQA фильтрует image hashes. Это хорошие механизмы.

Но `problem_key` выполняет лишь нормализацию строки и не находит paraphrases, переводы, изменённые числа/имена, общие шаблоны и общие fragments ответов. Нельзя исключить contamination родительской модели или teacher. Многократная настройка смесей/LR/prompt по одному официальному test subset создаёт adaptive overfitting. Источники: `experiments/corpus_100m.py:186-220`, `curriculum.py:60-65`, `distill_teacher.py:150-185`, `docs/SHRF_100M.md:33-44`.

Дополнительно:

- в external validation исключены direct-answer test pools, но нет отдельного train-derived direct validation; best выбирается по смешанной NLL других источников;
- bilingual/parameter variants разделяются непоследовательно и могут находиться в разных split;
- Fable dedup по raw JSONL row не равен conversation-level/semantic dedup;
- отбор continuation, отсутствующего verbatim в train, смещает validation и не устраняет остальной overlap;
- curriculum проверяет текущий corpus, но не contamination parent Fable.

**Исправление:** immutable official test, отдельный development set, frozen final eval, MinHash/LSH и semantic/template/operand clustering, document/conversation group split, data manifests и contamination statement для parent/teacher.

### 8.4. Optimizer и schedule недостаточны для scale-up

LR постоянен: warmup/decay отсутствуют в 100M, Fable и curriculum. 500M наследует LR от 100M без независимого sweep. Warm start создаёт новый optimizer и теряет moments, а parent загружается из FP16 inference export вместо FP32 training master — upcast не восстанавливает точность. Расширение 500M затрагивает почти исключительно FFN: SHRF memory, width/depth и local capacity почти не масштабируются. Источники: `experiments/train_100m.py:110-118,191-218,303-338`, `run_distill_500m.py:146-151`, `docs/DISTILLATION.md:3-13`.

Положительное: FP32 AdamW/master path, clipping, fused CUDA AdamW и function-preserving FFN expansion реализованы; новые columns получают градиенты. Но depth/width init и residual scaling для больших моделей не исследованы.

**Добавить:** FP32 parent warm starts, LR warmup+cosine/WSD, отдельный LR sweep по размеру, явные weight-decay groups, BF16, grad/update/weight/activation norms и per-source loss. Не расширять только FFN и называть это общим SHRF scaling law.

### 8.5. Gradient accumulation не эквивалентна единому token-weighted objective

Каждый microbatch нормируется отдельно, затем losses усредняются; при разном числе/весе supervised tokens это меняет глобальный objective. Полный FP32 `[tokens,vocab]` logits также станет memory bottleneck при большом vocabulary/context. Источники: `experiments/train_100m.py:42-45,308-327`.

**Исправление:** глобальное суммирование weighted token loss/weight по всем microbatches, packed/unpacked equivalence test и chunked/fused cross entropy.

### 8.6. Checkpoint/resume содержит реальные пробелы

Хорошо: `train_100m` сохраняет FP32 model/optimizer/scaler/RNG/sampler state, использует atomic replace и previous recovery; smoke проверил reload между двумя шагами.

Дефекты:

- обычный `--resume` не умеет повторно экспортировать/evaluate после crash между последним `training.pt` и `model.pt`;
- нет code revision/dependency snapshot/loss implementation version в checkpoint identity;
- Fable resume не сохраняет Torch/CUDA RNG;
- curriculum создаёт latest checkpoint, но не имеет полноценного resume path;
- список всех уникальных sample indices не масштабируется на миллиарды документов;
- нет rank/distributed sampler и sharded checkpoint state.

Источники: `experiments/train_100m.py:121-138,176-190,222-259`, `fable.py:228-241,268-271`, `curriculum.py:219-221,265-299`.

### 8.7. Evaluation слишком мал и смешивает разные метрики

- NLL часто считается на 4–8 примерах; один direct NLL охватывает всего 34 target tokens — недостаточно для ranking моделей.
- Per-token NLL разных tokenizers нельзя сравнивать напрямую; нужен bits/UTF-8 byte на одинаковом raw text.
- Validation включает control/final/end tokens и unweighted NLL, тогда как train использует weighted answer/work/end: улучшение может отражать форматирование, а не reasoning.
- Строгий numeric parser следует дополнить split на format failure, parse failure, wrong answer, truncation/EOS.
- 12/24 generation tokens у разных tokenizers не дают эквивалентный символьный budget; teacher truncation скрывается как пустой ответ без отдельной метрики.
- 64 GSM8K/64 ChartQA не заменяют полный protocol; оценка best и final на test не должна использоваться для выбора лучшего test checkpoint.
- 100M direct получил 0/64 exact answers; это негативный фактический результат, а не только отсутствие доказательства.

Источники: `results/shrf_100m_direct.json`, `experiments/train_100m.py:44-72`, `evaluate_distill.py`, `docs/DISTILLATION.md:202-210`.

### 8.8. Нет производительного и распределённого data/training стека

Отсутствуют DDP/FSDP/ZeRO/tensor parallelism, sequence packing, потоковые shards и производительные dataloaders. Весь tokenized corpus загружается как Python JSON в память. Sampling with replacement по source weights не выражает точный epoch/token budget. `text_tokens_per_second` считает входные, а не supervised tokens. Нет MFU/actual FLOPs/energy/cost и отдельного profiling SHRF solves. Источники: `experiments/train_100m.py:152-153,212-218,293-347`, `reasoning.py:61-70`.

Только weights+gradients+FP32 Adam примерно требуют 1,6 GB для 100M, 8 GB для 500M, 16 GB для 1B и 112 GB для 7B до activations/workspace. Это делает distributed memory plan обязательным задолго до 7B.

### 8.9. Реалистичная лестница 100M → 1B → 7B

Числа токенов ниже — **стартовые ориентиры для исследования**, не гарантия качества и не точные scaling laws SHRF.

1. **Сначала correctness и настоящий 100M baseline.** Зафиксировать код/config/data, сделать resume equivalence, global accumulation, packing и scheduler. Pretrain на общем natural corpus с context 1k–2k; начать со стабильности на 100–300 млн tokens, основной compute baseline порядка 2 млрд tokens. Сравнить SHRF, same-size optimized GQA, сильный recurrent/linear baseline и local-only при iso-params, iso-FLOPs и отдельно iso-cost.
2. **Переход 100M→300M→1B.** Сбалансированно менять width/depth/FFN и доказанные SHRF bottlenecks; начальный 1B budget порядка 20 млрд tokens. FSDP/ZeRO, BF16, per-rank sampler, sharded checkpoints, профилирование custom ops. Сначала interpolation и stability gates.
3. **7B только после положительного 1B.** Порядок 140 млрд tokens как Chinchilla-like минимум, но практический quality budget может быть больше. Multi-node FSDP, автоматический restart/failure recovery и отдельная long-context стадия. SFT/distillation поверх уже обученной base LM, а не вместо pretraining.

**Gate перед каждым ростом:** 2–3+ воспроизводимых seed/контрольных запуска, заранее зафиксированная validation primary metric, отсутствие систематических downstream регрессий и доказанное преимущество или parity при заданном полном бюджете. Если 1B не улучшает 100M или сильный baseline доминирует, 7B-run не оправдан.

### 8.10. Протокол честного сравнения

Разделять iso-parameters+tokens, iso-training-FLOPs и iso-wall-clock/hardware/cost. Публиковать bits/byte на общем raw text, полные official downstream suites, CI/seeds, raw outputs, EOS/truncation/format failures. Заранее фиксировать checkpoint selection, prompt, precision, generation budget, stop conditions и primary metric. Для distillation учитывать teacher calls/tokens/cost и весь предыдущий training compute родителя. Teacher/другая большая модель — reference/ceiling, не доказательство compute-efficient parity SHRF.

## 9. Аудит результатов: подтверждённые числа, ошибки и недостающее provenance

Аудитор проверил все 29 `results/*.json` и соответствующий benchmark-код без повторения дорогих обучений. Многие таблицы арифметически совпадают с JSON, но есть серьёзные исключения.

### 9.1. P0 для воспроизводимости — основной seed-37 synthetic блок не подтверждён текущими raw files

`RESULTS.md:29-42` публикует CUDA/160 steps/100% по пяти задачам и конкретные секунды для seed 37. Но текущий `results/experiments.json`, который читает `summarize.py`, содержит CPU/2 steps/batch 2, низкие accuracy и вообще не содержит `runs.needle`. Опубликованные тренировочные секунды и значения не найдены в других текущих JSON.

Следовательно, seed-37 dense load, distance и decoy таблицы также не имеют подтверждающего raw provenance в репозитории. До восстановления правильного JSON эти строки следует считать **неподтверждёнными**, а не фактическими результатами. Нельзя смешивать seed-73 подтверждённые данные с отсутствующим seed-37 источником.

### 9.2. P0 для воспроизводимости — публичная CPU latency не совпадает с доступными JSON

`RESULTS.md:123-126` и README публикуют `6.701/0.306` и `10.560/1.131 ms/token`. Доступные `rust_bench*.json` содержат другие значения: small Torch/Rust `5.454/0.159`, `5.686/0.256`, `6.282/0.263`; large `8.723/0.577`, `9.350/0.961`, `9.360/0.889`. Текущий `summarize.py` читает `rust_bench.json`, поэтому не воспроизведёт публичную таблицу.

Rust speedup присутствует и в альтернативных JSON, но опубликованные конкретные величины имеют неизвестный источник. Дополнительно `bench_rust.py:23-27` проверяет numeric parity только на первых `min(64,tokens)` выходах, а не на всех 300.

**Исправление для обоих пунктов:** восстановить сырые per-run files или заменить таблицы воспроизводимыми данными; сохранить commit/source/config/hardware/dtype и каждый raw timing. Не перезаписывать legacy smoke под каноническим именем.

### 9.3. P1 — SHRF FLOP calculator противоречит собственной спецификации LU

`docs/COMPLEXITY.md:3,31` задаёт multiply-add как два FLOPs и ведущий factor/solve `F(p)=2p³/3+2p²q`; `shrf/complexity.py:31-35` использует `p³/3+2p²q`. На каждый solve теряется `p³/3` относительно спецификации. Опубликованные D11/D9 MFLOPs занижены примерно на 0,7–0,9%; это не меняет порядки, но является реальным accounting bug перед equal-FLOPs сравнениями.

Например D11 prefill/decode по документированной формуле — примерно `3.244581/2.921984 MFLOPs` вместо `3.217957/2.895360`. Следует выбрать и математически обосновать единую LU/Cholesky accounting convention и синхронизировать код/docs/JSON.

### 9.4. P1 — одинаковые номинальные language-конфигурации дают разные результаты без версии кода

Для seed 79 `shrf_local` в двух JSON: `3.042311` и `3.055613 bpb`; для seed 45: `3.100267` и `3.162806 bpb`. Нет commit/timestamp/source hash, объясняющего разницу. `summarize.py` последовательно перезаписывает совпадающие модели из более поздних файлов, скрывая неоднозначность provenance.

**Исправление:** run ID, immutable config/source/data hashes, явные версии и недопущение silent overwrite одной метрики разными экспериментами.

### 9.5. Что действительно подтверждено сырыми данными

- Арифметика MHA/GQA FP16 KV и SHRF resident GB, а также D9 ratios, совпадает с `results/complexity.json`; это **модельная memory accounting**, не измеренный полный footprint.
- MHA/GQA leading-matmul FLOP formulas согласованы с заявленной моделью; полная стоимость LM/kernel/memory traffic не включена.
- GPU prefill tokens/s и относительное ускорение новой SHRF над старой SHRF совпадают с `prefill*.json`.
- Основной synthetic seed 73, ablations и numeric probes совпадают с соответствующими JSON.
- README Tensorov Math/School/Replay и digit-module totals совпадают с агрегированными результатами.
- Snapshot 128/128 против 8/128 и million-token 2/2 подтверждён сохранёнными JSON.

Это подтверждает **соответствие отчёта наличным агрегатам**, но не независимое качество каждого ответа: per-example generations часто не сохранены.

### 9.6. Baselines недостаточны для comparative claims

Единственный обученный Transformer baseline — tiny GQA. Большие MHA/GQA есть только в calculator; KDA/FDA/linear attention/DeltaNet/RetNet/Mamba отсутствуют как обученные controls. Python-doc модели token-matched, но имеют разные параметры и очень разный wall-clock. Recorded `tokens/s` исключает validation интервалы. Ablations с разными E/r/m не equal-parameter/FLOP.

Общий RNG связывает model initialization и training batches: модели с разными shapes потребляют разное число random draws, поэтому одинаковый seed не гарантирует paired эпизоды. Rank corruption меняет RNG consumption до eval и может сравнивать разные эпизоды. Источники: `experiments/harness.py:19-30,53-71`, `language.py:176-200`.

`language_hybrid_audit.json` не является адекватным полноценным hybrid control: при четырёх слоях три SHRF и один GQA, а hybrid не получает те же local/gated пути `shrf_gated`.

### 9.7. Различие gated SHRF/local-only слишком мало для сильного вывода

Seed 45 gated хуже local примерно на `0.00979 bpb`, seed 79 лучше примерно на `0.00117 bpb`. Два seeds без uncertainty не устанавливают победителя. При этом training throughput local-only примерно в 19 раз выше в одном сохранённом run. Правильная формулировка README — вклад forest unresolved; сильные comparative claims недопустимы.

### 9.8. Малое число независимых единиц и отсутствие CI

Подтверждённый synthetic seed 73 один; ablations один seed; needle_blocks один; long/native length один; language два. Nonlinear probe хранит среднее по 10 sketch seeds без spread; timings хранят медиану без raw repeats. 512 scored MQAR tokens — это 128 эпизодов × 4 запроса, не 512 независимых episodes. Long conditions обычно 16 episodes, 128k — 8, Rust million — 2, shared-vocab million — 1.

Для иллюстрации Wilson 95% lower bound при независимых episodes: 16/16 ≈80,6%, 2/2 ≈34,2%, 128/128 ≈97,1%. Это не готовые CI для зависимых запросов, а демонстрация, почему «100%» на двух episodes нельзя превращать в общий закон. Нужны paired per-seed differences, cluster bootstrap по episode/document и training seeds.

Math→School→Replay последовательно адаптируются по предыдущим результатам: School logic повлиял на Replay schedule, поэтому этот набор уже не является полностью нетронутым final test.

### 9.9. Synthetic экстраполяция не равна естественному длинному контексту

Длинные runs обучаются примерно на 80–96 tokens и оцениваются до 128k/1M в том же генераторе. Длинные 32k/128k условия не имеют decoys; filler/fact vocab разделены; decoy keys исключают queried key, что не тестирует same-key contradiction/overwrite. Primary decoy eval только 32 episodes; shared-vocab million 1/1.

Положительное: topic/prompt exact splits, held-out aliases, отсутствие oracle write mask в основном training и operand-level reservation действительно реализованы. Но это не оценивает natural 128k perplexity, тысячи релевантных фактов, same-key recency, multi-hop, семантически похожие distractors и холодную стоимость retrieval.

### 9.10. Benchmark-программа для замены сильных архитектур

**Модели:** pure SHRF, gated local+SHRF, local-only, MHA/GQA, KDA/FDA через reference implementations, Performer-like linear attention, DeltaNet/Gated DeltaNet или RetNet, Mamba/Mamba-2. Все версии/kernels/numerics зафиксировать; best official kernels для каждого семейства.

**Training tracks:**

1. iso-token с общим tokenizer/data order/2k–4k context и базовым backbone;
2. iso-parameter с total и non-embedding counts;
3. iso-training-FLOPs через profiler и исправленный calculator;
4. отдельный iso-wall-clock/cost systems track, не подменяющий FLOPs;
5. одинаковый hyperparameter tuning budget по validation, а не один LR для всех.

**Data:** immutable manifests/SHA, document/repo-level splits, exact+n-gram+near-duplicate contamination checks, отдельные books и repositories, final test не используется для schedule/architecture.

**Long-context battery:** RULER/LongBench-style внешние subsets и controlled generators с 1/10/100/1000/10000 bindings, multi-query/multi-hop, semantically similar distractors, same-key contradictory updates, recency, случайные позиции, paraphrases, aggregation/counting и natural rare-span copy.

**Systems:** только качественные checkpoints и end-to-end LM; TTFT/prefill, decode после 512/2k/8k/32k/128k cached tokens, batch 1/8/32, 128 generated tokens, peak VRAM/RAM/workspace/weights/hot/cold/I/O. Минимум 10 warmups и 30 measurements в 3+ свежих процессах; сохранять все timings, median/IQR/p95/CI и OOM без silent shortening.

**Статистика:** ориентир 5 training seeds для дорогих LM и 10 для дешёвых synthetic; paired data/order, per-seed и per-document predictions, cluster bootstrap, effect sizes, поправка на множественные сравнения. Главный результат — quality↔training compute↔decode latency↔полная память Pareto frontier.

## 10. Инженерия, open-source release и adoption

### 10.1. P0 — отсутствуют лицензии на код и веса

В корне и `SHRF-publish/` нет `LICENSE`/`NOTICE`; Python и Cargo metadata не объявляют лицензию. Проверенные checkpoint ZIP также не имеют условий использования. Без лицензии публикация кода не даёт пользователям права использовать, изменять и распространять его. Для весов и производных данных нужна отдельная политика. Tensorov/upstream, teacher outputs и ChartQA GPL-3.0 требуют явного provenance/legal review. Источники: `pyproject.toml`, `rust/shrf-core/Cargo.toml`, `docs/DISTILLATION.md:218-226`.

**Необходимо:** OSI-лицензия кода, отдельные model/data terms, `NOTICE`, machine-readable data/model cards и проверка прав redistribution. Нельзя автоматически переносить лицензию dataset на производные веса без анализа.

### 10.2. P0 — нет единого канонического исходного ревизионного состояния

Внешний `D:\SHRF` имеет `main` без коммитов и untracked исходники. Вложенный `SHRF-publish/` содержит отдельный репозиторий с `origin/main=38e9bf1`, при этом там 23 modified/untracked записи; среди untracked находятся decoder, 100M trainer/corpus, docs/tests/results. Внешнее дерево дополнительно расходится с вложенным. Нельзя установить commit, соответствующий README, результатам и весам.

**Необходимо:** выбрать один canonical repository, синхронизировать поддерживаемые файлы в один release commit и привязать каждый checkpoint/result к SHA. Это задача владельца репозитория; аудит не выполнял git mutations.

### 10.3. P0 — ZIP/bundle устарели и не являются актуальным релизом

`SHRF.zip` содержит 58 файлов, но не включает packaging metadata, license, decoder, 100M trainer и современные docs. `SHRF.bundle` технически валиден, но его HEAD отстаёт от вложенного repo и не содержит незакоммичённые изменения. Оба исключены из Git.

**Исправление:** релизные source archives/sdist/wheels только из tagged commit в CI с SHA-256; локальные архивы промаркировать как исторические эксперименты или не использовать как release channel.

### 10.4. P0 — свежий checkout не даёт доступа к рекламируемым чекпоинтам

README ведёт генерацию по локальным путям, а `checkpoints/` и `*.pt` исключены из Git. Локальные чекпоинты занимают около 3,97 GB decimal, но не имеют стабильного публичного download API в документации. Команды продолжения 100M требуют уже существующие parent files.

**Для каждой модели:** immutable Hub/release revision, веса+полный config+tokenizer, checksums, лицензия/model card, source commit/format version и одна рабочая команда download→generate. Иначе README demo не воспроизводится новым пользователем.

### 10.5. P1 — wheel не содержит задокументированные CLI и native backend

Package discovery включает только `shrf*`; основные train/generate/tokenizer команды находятся в `experiments/` и не попадут в wheel. `[project.scripts]` отсутствует. `RustSHRF` ищет DLL/shared library в исходном `rust/shrf-core/target/release`, а Rust source/binary не являются упакованным extension. Источники: `pyproject.toml:16-18`, `shrf/rust_backend.py:24-30`.

**Нужны три проверенных установочных пути:** pure Python wheel; native wheels для Windows/Linux/macOS с resource-based loading; research/training extra или отдельный пакет с tokenizer/train/generate и console scripts. Cargo должен задать `rust-version`, repository/license и поддерживаемые crate types.

### 10.6. P1 — нет CI, а документированная команда пропускает часть тестов

Workflow отсутствуют. `docs/REPRODUCING.md:6-10` рекомендует `python -m unittest discover`, который не выполняет 25 top-level pytest tests. Native parity silently пропускается при отсутствии DLL. `pytest.ini` добавляет checkout в `pythonpath`, поэтому не проверяет установленный wheel.

**CI gate:** полный pytest; обязательная native job без skip при missing library; cargo test; build sdist/wheel→чистая установка→import/CLI smoke; матрица Python/OS/Torch CPU и выбранные CUDA; checkpoint backward compatibility; lint/type/security checks.

### 10.7. P1 — исследовательская среда не зафиксирована

Открытые dependency ranges допустимы для library, но недостаточны для research reproduction. Нет dev/test/docs/vision extras и constraints/lock для экспериментов; Pillow отдельно упоминается только в docs. Training metadata не содержит полные версии Python/Torch/CUDA/Rust/OS/driver и code commit.

**Добавить:** reasonable library ranges + research constraints, dev/test/vision/native/HF extras и полный environment/data/source manifest в каждом run. Положительный пример уже есть: `fetch_distill_data.py:38-71` фиксирует Hub revision и SHA-256.

### 10.8. P1 — отсутствует стабильный публичный model API и HF integration

Top-level exports только `SHRFConfig`/`SHRFLayer`. Decoder возвращает custom tuple, не принимает стандартный labels/generate config; tokenizer остаётся в experiments. Нет AutoConfig/PreTrainedModel adapter, save_pretrained/from_pretrained, safetensors, GenerationConfig и Hub serialization. Веса используют custom `.pt` formats.

**Добавить:** стабильный config/cache/state schema и migrations; перенести supported tokenizer/inference из experiments; `safetensors`; optional HF adapter/pipelines/Trainer/Accelerate без обязательного `trust_remote_code=True`. Не копировать интерфейс `past_key_values` механически — recurrent state имеет другие операции и ограничения.

### 10.9. P1 — distributed/data/serving инфраструктура отсутствует

CLI не выбирает `cuda:N`; всё обучение на одном process/device; corpus материализуется через `json.load`; 500M launcher требует single CUDA GPU. Rust batch-one CPU. Это повторяет training bottlenecks и блокирует практическое adoption. Нужны device index→DDP→FSDP по профилю, streaming shards, BF16 numerics и стандартный local/generation serving API.

### 10.10. Что должно быть в публичном release кроме кода

- Changelog, версия схемы config/state/archive и совместимость чекпоинтов.
- Issue/PR templates, contribution guide, security contact и responsible disclosure.
- Model cards с реальными маленькими training budgets, ограничениями и неподтверждёнными claims.
- Reproduction manifest и отдельные статусы verified/legacy/smoke для каждого JSON.
- Benchmark harness, который любой внешний исследователь может запустить без скрытых local artifacts.
- Документированные limitations/safety: memory poisoning, archive confidentiality/deletion, недоверенные checkpoints и неправильные уверенные generations.

Эти функции не улучшают математику SHRF напрямую, но без них даже сильный результат не станет широко принятой основой экосистемы.

## 11. Rust backend и C ABI

Проверки субагента: `cargo test --locked` — 6/6 passed; Python native unittest — passed; `cargo clippy --all-targets -- -D warnings` и `cargo fmt -- --check` — passed. Это не исключает adversarial defects ниже.

### 11.1. P0 — Rust и PyTorch расходятся в shrinkage при малом positive `n`

Rust при `n<=1e-8` обнуляет prediction, mean и variance сразу. PyTorch обнуляет только prediction, но вычисляет `mu_v`/`sigma2` через `safe_n=max(n,1e-8)`, и эти значения влияют на between/kappa/lambda. Поэтому различие меняет иерархическое доверие к child, а не только округление. Источники: `rust/shrf-core/src/lib.rs:228-253,486-509`, `shrf/stats.py:38-60`, `shrf/layer.py:244-256`.

Воспроизведённый legal-config сценарий с `tau=1e-3`, очень малым `kappa_min` и tiny positive writes дал:

```text
PyTorch: [0, 0, -1, -0.9999999800008992, -0.9999999877183383]
Rust:    [0, 0, -1, 1, 1]
```

При стандартном `kappa_min=0.25` эффект обычно мал, поэтому обычные parity-тесты его пропускают.

**Исправление:** повторить точную `stats.fit` семантику: настоящий `n` для shrinkage, `safe_n` для fit, вычисление mean/variance/fallback и обнуление только pred при малом `n`. Добавить сценарий в оба differential suites.

### 11.2. P0 для C consumers — config overflow/OOM/panic может завершить host process

`d/trees/r/q/m/beam` не ограничены; размеры вычисляются обычными `usize` операциями и последующими infallible allocations. Debug может panic на overflow, release — wrap и panic на indexing/capacity, OOM allocator может abort. `extern "C"` не имеет panic boundary. Источники: `rust/shrf-core/src/lib.rs:58-77,206-215,361-379,570-603`.

**Исправление:** checked add/mul для всех размеров, byte/stream/resource limits, `try_reserve_exact` и контролируемый error до allocation, config fuzz. `catch_unwind` лишь последняя линия и не спасает от OOM.

### 11.3. P0 для C consumers — полный alias/exclusivity contract не исключает Rust UB

`shrf_decode` документирует disjoint `x/out`, но не `weight/out`. C caller может передать один buffer как mutable output и immutable weight, создав пересекающиеся Rust slices и UB. `shrf_set_weights` требует exclusive state borrow, но комментарий ограничивается «live handle». Python wrapper выделяет отдельные buffers и использует Lock, поэтому обычный Python path не затронут. Источники: `rust/shrf-core/src/lib.rs:606-621,656-692`.

**Исправление:** официальный C header и полный contract размеров/lifetimes/disjointness/exclusive state для всех APIs; checked runtime overlap detection и error code; ABI versioning.

### 11.4. P1 — после ошибки prefill сохраняет скрытый accepted prefix

Rust последовательно мутирует state. При ошибке возвращается accepted count, но Python выбрасывает ValueError без outputs/structured accepted position. Полный retry без reset повторно запишет prefix. Аудит подтвердил, что после исключения на втором token состояние точно равно успешному prefill первого. Источники: `rust/shrf-core/src/lib.rs:698-705`, `shrf/rust_backend.py:98-105`.

**Выбрать контракт:** streaming structured result `{accepted, partial_output, error}` либо atomic prefill через preflight/rollback. Документировать retry/reset.

### 11.5. P1 — transient allocations находятся в Python wrapper

Каждый `step` создаёт FP64 output, для низкой точности ещё FP64 input и результат исходного dtype. Для FP32 transient составляет порядка `20d` байт без исходного tensor/allocator. Prefill хранит полные FP64 input/output и результат; дополнительный range check проходит весь input. Constructor `np.concatenate` создаёт полный FP64 weights перед вторым копированием Rust. Источники: `shrf/rust_backend.py:60-105`, `rust/shrf-core/src/lib.rs:693-695`.

**Добавить:** `step_into/prefill_into`, caller-owned reusable workspaces без возврата mutable reused buffer, zero-copy FP64 fast path, bounded prefill chunks и separate cold upload/wrapper benchmark. Не выдавать Python wrapper за zero-allocation native path целиком.

### 11.6. P1 — serial per-node Cholesky ограничивает масштабирование за пределами текущих shapes

Каждый посещённый node последовательно проходит Cholesky; leaf sketch добавляет joint `(r+m)` solve. Текущие benchmarks используют `r=8`, `m=0/8`, `beam=2` и не измеряют большие r/m/beam/depth. При широкой модели могут доминировать projections, при малых d и больших r/m/B — тысячи serial solves. Источники: `rust/shrf-core/src/lib.rs:147-185,255-290,457-475`.

**Направление:** собрать fits независимо и применять batched/threshold-parallel factorization с профилированием; не распараллеливать слепо. Для GPU нужен специализированный batched small-matrix solver, а не перенос циклов.

### 11.7. P2 — benchmark и tests имеют подтверждённый numerical blind spot

`bench_rust.py` сравнивает только первые `min(64,tokens)` обычных Gaussian outputs в двух конфигурациях. Native unit test короткий. FFI test проверяет null/overflow len, но не overflowing Config. Все стандартные проверки проходят при adversarial shrinkage mismatch почти 2 и смене знака.

Benchmark не включает constructor/library/weight upload/state allocation, полную память, cold start, batch и p95/p99. Это ограниченный steady-state single-layer batch-one microbenchmark.

**Добавить:** step≡prefill≡PyTorch для всех lag/shrinkage/sketch/decay/context; zero/tiny n, legal extreme kappa, hard routing, tiny weights, offsets/fallback; partial failure/retry; empty/one/chunk boundaries; randomized differential/config/FFI fuzz; обязательную native CI job.

### 11.8. P2 — bench CLI принимает нулевые/отрицательные counts

`--tokens 0` приводит к `torch.stack([])`, `--repeats 0` к median пустого списка, отрицательные также завершаются неконтролируемо. Источник: `experiments/bench_rust.py:23-57`.

**Исправление:** positive-int argparse validator и полный run manifest с rustc/source/library hash/OS/build flags.

### 11.9. Что в Rust уже подтверждено корректным

Weight layout, successor binding/first suppressed write, value origin, affine/sketch layouts, route tie-break, обычные contextual history и decay parity проходят. Cholesky обрабатывает RHS и invalid pivots. Null/alignment и `len*d` byte bounds частично проверены. Python CDLL/buffer lifetimes и Lock/idempotent close корректны в обычном использовании. Rust per-step allocation отсутствует именно в core; FP16/BF16/FP32 означают conversion в FP64, а не native low-precision execution.

### 11.10. Production backend roadmap

- Структурированные `INVALID_CONFIG/INVALID_INPUT/PROJECTION_RANGE/BUFFER_OVERLAP/OOM/PARTIAL_ACCEPT` errors вместо общих bool/usize.
- Версионируемая сериализация полного state и model fingerprint; pool независимых handles и quotas на FP64 bytes/stream.
- Cache fork/rollback/reorder/remove_finished, copy-on-write+touched-node undo для speculative/beam.
- Cancellation/backpressure/telemetry fallback, clamp, occupancy, allocations, p50/p95/p99.
- GPU отдельный проект: fused routing/update/scan, batched solves, CUDA graphs, independent per-stream states и CPU/GPU parity.
- Windows/Linux/macOS wheels, официальный C ABI header, ASan C harness, debug/release/config/pointer fuzz и подписанные reproducible binaries.

## 12. Reasoning, arithmetic и multimodal experiments

### 12.1. P0 — текущий `--direct-math` pipeline сломан

`corpus_100m.py` сначала выполняет `training=tokenize(...)`, превращая примеры в `(ids, labels, weights)`, затем `direct_rows(train["gsm8k"])` ожидает исходные `ReasoningCase` с `.domain/.prompt/.answer`. Результат — `AttributeError` при корпусе с `--direct-math`. Это блокирует документированный direct recipe и свежий 500M launcher, который всегда передаёт флаг. Сохранённые результаты следовательно получены на другой/прежней версии исходников. Источники: `experiments/corpus_100m.py:251,283-295`, `run_distill_500m.py:97-100`.

**Исправление:** формировать direct rows из raw GSM8K cases до tokenize и добавить end-to-end CLI prepare regression, а не только unit-тест `direct_rows` на уже подготовленных raw objects.

### 12.2. P0 — официальный GSM8K test влияет на выбор `best.pt`

`curriculum.py:71-74,257-279` помещает официальный `gsm_test.jsonl` в eval domains и использует macro BPB для checkpoint selection. Это test leakage через model selection даже без test prompts в train. Следующая reasoning-цепочка начинается с выбранного так `shrf_distilled/best.pt`.

BPB также слабый критерий reasoning: сохранённые метрики показывают почти нулевые exact scores при улучшавшемся BPB.

**Исправление:** train/development/final test полностью разделить; development generation metric заранее зафиксировать, официальный test запускать один раз после всех решений.

### 12.3. P0 для выводов — School→Replay improvement получен на exam, который уже управлял обучением

`results/tensorov_replay.json:426-430` прямо содержит `same_evaluation_as_school=true` и `school_logic_score_informed_replay_schedule=true`. Увидев падение logic 11→6, авторы изменили schedule и затем сообщили 15/18 на тех же 18 заданиях. Это validation-driven tuning, не независимый held-out result. Последовательные Math/School/Replay на тех же маленьких exams разделяют эту проблему.

**Необходимо:** новый frozen exam с новыми seed, формулировками и структурами задач после фиксации модели.

### 12.4. P1 — ChartQA test может попасть в best selection в поддерживаемом CLI-сценарии

Если заданы только `--chart-train` и `--chart-test` без `--chart-validation`, heldout key называется `chartqa`. External best-selection исключает только ключи на `-test`, поэтому этот официальный test остаётся в validation NLL. Launcher с явным validation split избегает ветки, но публичный двухсплитовый CLI допускает её. Источники: `experiments/corpus_100m.py:269-276`, `train_100m.py:264-269,361-368`.

### 12.5. P1 — Tensorov почти целиком представлен усечёнными answer prefixes

Из 4429 использованных Tensorov примеров 4401 truncated, только 28 полных. Для truncated не supervised END; при context 192 модель часто видит лишь начало длинного ответа. Это плохо обучает полный `WORK→FINAL→END` и завершение решения. Проверка сообщения «No complete Tensorov examples» фактически проверяет наличие любых, включая truncated. Источники: `experiments/reasoning.py:42-58,146-163`, `checkpoints/shrf_tensorov_reasoning_v2/metrics.json`.

**Исправление:** публиковать complete/truncated по источникам и loss masks, отдельно обучать/оценивать завершение; увеличить context либо фильтровать/сегментировать с сохранением смысла, а не накапливать короткие начала.

### 12.6. P1 — четыре unique Tensorov logic examples многократно доминируют sampling

В пуле четыре примера, а `logic/tensorov` выбирался 216 раз в базовом run — около 54 повторов на пример при фиксированной source probability независимо от числа unique examples. Math/School повторно используют те же четыре. Это стимулирует memorization и не измеряет обобщение. Replay только ограничивает источник поздней точечной политикой. Источники: `experiments/reasoning.py:361-376`, metrics.

**Исправление:** unique-example/epoch sampling, явный repeat factor по источникам и новые held-out logic structures.

### 12.7. P1 — reasoning metrics не измеряют WORK и не изолируют SHRF memory

Обычный decode отбрасывает всё до FINAL; exam проверяет конечное число/строку/три функции; `text_scores` teacher-forced BPB только ответа. Промежуточные шаги, ссылки на условие, исправление ошибок и использование ранее записанных фактов не проверяются. Нет full/local-only/no-memory/GQA ablation на тех же reasoning tasks.

Задачи узки: два math-шаблона, AND/OR/XOR и порядок трёх имён, код `a*x-b`, четыре school-шаблона. 16/18 Python в Replay преимущественно означает заполнение одного шаблона, не общий программный reasoning.

**Добавить:** correctness каждого шага, WORK↔conditions↔FINAL consistency, unseen composition/depth, negation/irrelevant/missing information, evidence selection и long-range revision задачи при matched controls.

### 12.8. P1 — сильные structured scores принадлежат отдельному алгоритму, не decoder

Финальный Replay learned decoder: GSM8K 1/24, signed algebra 0/24, physics 0/24, equal-group 0/24, short arithmetic 4/32. Specialist решает сотни structured prompts, но `--arithmetic` перехватывает supported prompt **до вызова decoder**. DigitCell компилируется в lookup, многоразрядные операции выполняет Python. Это полезный certified calculator, но не learned SHRF reasoning. Источники: `results/tensorov_replay.json:302-424`, `experiments/reasoning.py:407-412`, `shrf/arithmetic.py`.

**Правильный product design:** decoder формирует structured tool call/план, калькулятор исполняет арифметику; отдельно публиковать routing coverage, parser/tool accuracy и end-to-end. Никогда не объединять tool-only и learned scores в одну метрику модели.

### 12.9. P1/P2 — distill verification подтверждает ответ, но не объяснение

Teacher demo принимается при разрешённом тексте и правильном FINAL; корректность арифметических шагов и WORK↔FINAL не проверяется. ChartQA WORK может приниматься по совпадению с первой reference label без доказательства чтения chart. Student способен выучить fluent неверные рассуждения с правильным ответом. Источники: `experiments/distill_teacher.py:33-48`, `chartqa.py:137-147`.

**Добавить:** executable/verifiable derivation где возможно, step-level critic только как отдельно оценённый инструмент, consistency checks и samples ручной проверки.

### 12.10. P2 — arithmetic exam смешивает язык и операцию

Генератор создаёт EN/RU пары, затем независимое shuffle и выбор первых восьми rows разбивает пары. Сохранённый дисбаланс 13 EN/19 RU, для сложения 1 EN/7 RU. Поэтому сравнение операторов смешано с языком. Источники: `experiments/reasoning.py:104-110,174-179`, `results/tensorov_math.json:227-239`.

**Исправление:** стратификация по операции×языку и paired evaluation.

### 12.11. P2 — генератор создаёт физически неверные word problems, которые runtime specialist отклоняет

`a,b,c` независимы, поэтому `c>a*b`: например было `4×5`, отдали 21, ответ −1. В read-only probe seed 62/3500 cases найдено 14 таких примеров. Decoder обучается на отрицательном количестве предметов, тогда как `structured_answer` возвращает None при negative remainder. Источники: `experiments/reasoning_data.py:114-128`, `shrf/arithmetic.py:228-232`.

**Исправление:** ограничить `0<=c<=a*b` для физических объектов либо явно маркировать signed abstract arithmetic; единые validity rules у train/tool/test.

### 12.12. P2 — импорт диалогов теряет необходимый контекст

Tensorov берёт первую подходящую user/assistant пару и отбрасывает предыдущие turns; OpenAssistant берёт непосредственный parent без полного ancestor path. Ответ может ссылаться на отсутствующий контекст, создавая шумные supervised data/BPB. Источники: `experiments/reasoning_data.py:43-56`, `curriculum_data.py:121-130`.

**Исправление:** сохранять весь допустимый ancestor path или фильтровать context-dependent ответы; тестировать multi-turn reconstruction.

### 12.13. P2 — reasoning checkpoints и generation protocol не полностью воспроизводимы

Каждый eval перезаписывает `model.pt`; нет optimizer/sampler RNG, best-by-generation, resume state и raw exam predictions. Нет SHA256 parent/datasets и code revision. Student/teacher получают одинаковые числа tokens разных tokenizers, но не равный символьный/compute budget; teacher non-stop превращается в пустой prediction, truncation rate не публикуется. `decode_batch` молча берёт последние context prompt tokens без truncation count.

**Исправление:** immutable run IDs и raw outputs, full resume/provenance, заранее равный character/byte и достаточный token cap, отдельные truncation/format metrics и предупреждение prompt truncation.

### 12.14. P2 — два ChartQA generation-пути используют разные правила

Внутренний `chart_generation` сравнивает только с первой answer label из tokenized row; внешний `evaluate_distill` принимает любой из answers. Метрики не являются одним protocol, внутренняя может занижать accuracy. Источники: `experiments/train_100m.py:93-107`, `evaluate_distill.py:40-43`.

### 12.15. Multimodal существует как plumbing, но не как подтверждённая способность

CNN image prefix, image training и generation реализованы — нельзя сказать, что multimodal полностью отсутствует. Но checked-in 500M результат только два updates и неверные text/image outputs. Проверка разных images при одном prompt относится к teacher preflight, не student. Student smoke видит одно изображение; evaluator не имеет swapped/wrong-image control. Источники: `shrf/decoder.py:31-37,72-100`, `results/shrf_500m_vision_smoke.json`, `run_distill_500m.py:154-169`.

**Обязательные controls:** правильное/no/other image при том же вопросе, изменение только релевантной chart области, OCR/fine-print slices, все допустимые labels и image-ablation accuracy. Для реальных charts полезнее pretrained/frozen vision/OCR и multi-resolution, чем 128×128 CNN с нуля.

### 12.16. Путь к действительно полезному reasoning

1. Сначала исправить blocker и test-selection leakage, выпустить новый frozen eval.
2. Проверять procedural reasoning и исполнимость WORK, а не только FINAL/BPB.
3. Использовать arithmetic как прозрачный verifier/tool с отдельными метриками.
4. Доказать memory contribution на фактах за сотни/тысячи токенов, конкурирующих и обновляемых значениях, переносе между reasoning steps и persistent cross-session recall.
5. Для каждой задачи сравнивать full SHRF/local-only/no-memory/GQA/KDA/recurrent control при одинаковых данных/tokens и возможно params.
6. Не масштабировать 500M до устойчивого положительного сигнала на меньшем checkpoint.

## 13. Конкурентный ландшафт: GQA, KDA, FDA и другие памяти

Дата контекста — 22 ноября 2026 года. Внешние показатели ниже являются **author-reported результатами конкретных работ**, а не независимо воспроизведёнными в этом аудите.

### 13.1. «FDA» неоднозначно и может означать benchmark, а не архитектуру

В работах [Just Read Twice](https://arxiv.org/abs/2407.05483) и CyFA **FDA — information-extraction benchmark на отчётах FDA о медицинских устройствах**, dataset: [based-fda](https://huggingface.co/datasets/hazyresearch/based-fda). Такой FDA нельзя «заменить» архитектурой — его нужно добавить в evaluation.

Другие найденные значения включают [Frequency Decoupling Attention](https://arxiv.org/abs/2601.10373) для image compression и [Function-word De-Attention](https://arxiv.org/abs/2512.07222) для robustness vision-language моделей; это не установленная общая decoder-memory альтернатива KDA. Если пользователь имел в виду другую FDA/FeedForward Attention, нужна конкретная ссылка. До её получения нельзя выдумывать baseline.

### 13.2. С чем SHRF действительно должен сравниваться

| Семейство | Сильная сторона | Почему это обязательный конкурент для SHRF |
|---|---|---|
| [MHA](https://arxiv.org/abs/1706.03762), [GQA/MQA](https://aclanthology.org/2023.emnlp-main.298/), [MLA](https://arxiv.org/abs/2405.04434) | Точное content addressing, copy/order/span retrieval | Reference качества. GQA/MLA сжимают KV, но остаются `O(T)`; SHRF должен доказать не только меньший state, но и приемлемое качество. |
| Sliding/sparse attention | Точный bounded window и зрелые реализации | Простой сильный control локальности и памяти; дальний retrieval требует другого яруса, как и у SHRF. |
| [Linear attention](https://arxiv.org/abs/2006.16236), [fast weights](https://arxiv.org/abs/2102.11174) | Fixed-state recurrent associative matrix, parallel training | Ближайший вычислительный класс с тем же интерференционным bottleneck. |
| [DeltaNet](https://arxiv.org/abs/2406.06484), [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [RWKV-7](https://arxiv.org/abs/2503.14456) | Targeted delta correction и learned forgetting | Проверяет, нужен ли сложный forest, если delta-rule уже умеет обновлять ассоциации. |
| KDA / [Kimi Linear](https://arxiv.org/abs/2510.26692) | Channel-wise forgetting, DPLR/chunkwise kernels, сильная современная LM | Нужен layer-level KDA baseline и отдельно полный Kimi Linear. **Kimi Linear — гибрид 3:1 KDA:MLA**, его результат нельзя приписывать чистой KDA. |
| [Mamba](https://arxiv.org/abs/2312.00752), [Mamba-2](https://arxiv.org/abs/2405.21060), [Mamba-3](https://arxiv.org/abs/2603.15569) | Selective SSM, state tracking, optimized GPU-путь | Проверяет преимущество регрессионной памяти над выразительным recurrent state. |
| [Titans](https://arxiv.org/abs/2501.00663), [TTT](https://arxiv.org/abs/2407.04620) | Память как обучаемая модель/test-time update | Конкурент по online learning и более выразительной памяти, хотя optimizer/state/I/O сложнее. |
| [Raven](https://arxiv.org/abs/2607.25357), [CyFA](https://arxiv.org/abs/2609.36259) | Sparse slot updates, relative-time/learned clocks | Особенно близки к нужным SHRF interference/temporal улучшениям; свежие claims требуют независимого reproduction. |
| [Jamba](https://arxiv.org/abs/2403.19887) и recurrent+attention гибриды | Редкий attention возвращает exact addressing | Практический стандарт качества и памяти, даже если чистый SHRF проигрывает. |

### 13.3. Системный baseline — не наивный PyTorch attention

[FlashAttention-2](https://arxiv.org/abs/2307.08691) избегает материализации квадратичной attention matrix, а [PagedAttention/vLLM](https://arxiv.org/abs/2309.06180) управляет KV-cache и sharing. SHRF reference implementation нужно сравнивать с лучшими официальными kernels и serving baselines, отдельно маркируя стадию оптимизации каждого backend.

### 13.4. Какую планку задают внешние результаты

Официальный [Kimi Linear repository](https://github.com/MoonshotAI/Kimi-Linear) предоставляет kernels/checkpoints/HF/vLLM integration. Авторы полной гибридной модели заявляют до 75% снижения KV-cache и до 6× decode throughput на 1M в их условиях. Для SHRF это означает: формула меньшего state недостаточна — нужны открытая полная модель, kernels, стабильная ecosystem integration и равные качественные сравнения.

CyFA сообщает для state-matched 400M/15B-token experiment FDA accuracy: KDA 26,07, CyFA 42,60, Transformer 53,04. Это одновременно показывает значимость temporal memory design и то, что улучшение среди recurrent моделей ещё не даёт parity с полным attention. Нельзя переносить эти числа на SHRF без собственного идентичного run.

[Zoology](https://arxiv.org/abs/2312.04927) подчёркивает associative recall как источник разрыва efficient моделей и attention; [Just Read Twice](https://arxiv.org/abs/2407.05483) исследует memory–recall trade-off и порядок. Это прямо соответствует главным ограничениям SHRF: fixed state не может гарантировать сохранение неограниченного числа независимых фактов.

### 13.5. Что SHRF должен доказать для заявки на замену

**A. Полноценный LM:** 100M→400M→1B с общими tokenizer/data/order и независимо настроенными baselines; iso-params/FLOPs/GPU-hours/state bytes; общие LM и downstream suites, несколько seeds/CI.

**B. Реальные операции памяти:** MQAR до saturation, latest-value, n-е вхождение, ordered spans, natural induction/copy, multi-needle/multi-hop, shared vocabulary, aliases/noise, query-before/after-document; FDA, SWDE, SQuAD, NQ, TriviaQA, DROP, RULER/LongBench и repo-level code. Строить качество против числа записей и state bytes, не только длины.

**C. Вклад именно forest:** pure/local/local+SHRF/gated, physical forest/local disable, fixed/open gate, routing/shrinkage/sketch/consolidation ablations внутри одного protocol. Полезность должна расти с дальностью и быть статистически значимой.

**D. Length extrapolation:** zero-shot short→32k/128k/1M и отдельный равный continued-pretraining track; absolute/relative position, число фактов, recency и decay после многих updates. Prompt не должен silently обрезаться.

**E. Системная эффективность:** training tokens/s/peak/GPU-hours, TTFT/prefill, TPOT/decode p50/p99, continuous batching 1/8/32, 2k–1M, weights+workspace+hot+cold+index+I/O и стоимость fork/rollback. Решающий результат — полный Pareto, не одна asymptotic table.

### 13.6. Допустимые публичные claims по уровням доказательств

| Уровень | Допустимая формулировка |
|---|---|
| Сейчас | Экспериментальная fixed-hot-state regression memory с сильными отдельными synthetic associative recall результатами; часть старых таблиц требует восстановления provenance. |
| После языковых ablations и real retrieval | Перспективный long-range memory layer для указанных workloads. |
| После equal-budget полноразмерных runs | Конкурентоспособен с GQA/KDA/Mamba на перечисленных моделях, задачах и бюджетах. |
| После parity качества и доказанного системного преимущества | Может заменять attention в конкретном классе декодеров и serving-условий. |
| При остаточном GQA/SWA/MLA | Гибрид с явно указанным KV-cache, не attention-free замена. |

«Основа всех ИИ» требует ещё большего уровня доказательств — cross-domain, multimodal, action/continual и независимых reproduction. Это амбиция roadmap, а не текущий статус.

## 14. Что добавить: архитектурные и продуктовые «фишки»

Ни одна функция ниже не считается полезной заранее. Для каждой нужен ablation против более простого control и заранее определённый kill criterion.

### 14.1. P0 — SHRF-H: гетерогенная память вместо одного универсального формата

Добавить параллельные ярусы:

- **local FIR/conv** — ближний порядок и синтаксис;
- **SHRF semantic tier** — избыточные, компрессируемые statistical dependencies;
- **versioned exact episodic tier** — редкие high-entropy пары `(key,value,time,version)`;
- **cold learned index** — большие архивы без oracle leaf/time hints;
- опционально редкий GQA/SWA/KDA/delta mixer как сильный hybrid control.

Learned selector должен решать, что хранить точно, что агрегировать и что забыть. Exact tier не «обходит» информационный закон: он растёт с числом сохраняемых независимых фактов; выигрыш должен идти из selectivity и лучшего Pareto.

**Минимальный test:** SHRF-only, exact-only, SHRF+exact при равном полном memory budget на 1k–100k unique facts, aliases, revisions, order-sensitive событиях и natural rare facts. **Kill:** zero-SHRF не ухудшает primary metric на 3+ seeds или >95% полезных обращений вынужденно идут exact tier без systems выигрыша.

### 14.2. P0 — разделить routing probability, write confidence и statistical sample size

Сейчас одна soft mass участвует в записи, ridge и shrinkage. Добавить:

- `Σw²` и `n_eff=(Σw)²/Σw²`;
- отдельную normalized write semantics для one-shot facts;
- level-dependent ridge/shrinkage;
- routing confidence и query leverage как диагностику;
- explicit weighting contract при масштабировании всех weights.

**Test:** one unique write/leaf при росте D, uncertain/hard routes, weight rescaling invariance и calibrated OOD queries. **Kill:** улучшение исчезает против простой level-dependent ridge или hard-storage control при том же cost.

### 14.3. P0 — revision/delta/latest-value канал

Добавить timestamp/version и операцию overwrite/delta correction относительно текущего предсказания. Cumulative ridge остаётся baseline для стабильных статистик; latest-value exact канал — обязательный control.

**Test:** `k→v1→v2`, возврат к старому значению, unrelated facts в одном leaf, distribution shift. Метрики: новое значение, retention unrelated, численная стабильность и градиенты. **Kill:** delta хуже простой EMA/exact latest dictionary или дестабилизирует fits.

### 14.4. P0 — utility/value-aware routing с oracle upper bound

Сначала реализовать offline oracle assignment на маленьких эпизодах. Затем сравнить frozen random, текущий SGD learned, residual calibration и utility routing по фактическому `ΔRSS=RSS_parent-RSS_left-RSS_right` или supervised retrieval utility. Добавить отдельные read/write routes, adaptive beam и несколько route hypotheses только при доказанной пользе.

**Kill:** oracle почти не помогает — проблема в representation/basis, прекратить router tuning. Если oracle помогает, а learned utility router не закрывает заранее заданную часть gap на 3+ seeds при приемлемом overhead — остановить вариант.

### 14.5. P0/P1 — multi-timescale и selective retention

Заменить единый global decay на fast adaptive + slow semantic moments, per-record importance/protected facts, segment-level aging и temporal/positional keys. Добавить n-е occurrence и range/span queries.

**Test:** старый редкий важный факт, частые обновления, перестановки, порядок и 1M updates. Сравнить простой decay/EMA/learned clock. **Kill:** сложная retention не превосходит learned clock/decay при том же полном бюджете.

### 14.6. P1 — multi-head values и устранение rank bottleneck

Независимые `W_v` по деревьям/группам, concat predictions, tree-specific output projections и `q` как функция model width. Метрики должны включать total value width, rank, параметры/FLOPs и разнообразие ошибок деревьев, а не только split entropy.

**Kill:** качество не улучшается после учёта дополнительных params/compute; узкий bottleneck оказался полезной компрессией и не требует расширения.

### 14.7. P1 — query-calibrated uncertainty и adaptive memory policy

Оценивать leverage `(z-μ)ᵀ(S+ρI)^-1(z-μ)`, joint sketch residual, route uncertainty и fit calibration. Использовать uncertainty для выбора ancestor/leaf, beam, hot/cold admission и fallback — но только после reliability diagrams/OOD tests. Не выдавать текущий shrinkage sigma за calibrated confidence.

### 14.8. P1 — query-aware learned cold retrieval

Добавить query→candidate leaves/times через hash/ANN/LSH/product quantization + exact rerank, immutable version log, materialized per-leaf checkpoints+delta tail, async prefetch и admission cache. Recovery должен быть streaming и resource-bounded.

**Test без LM:** 1M natural/random embeddings, 128-bit payloads, aliases/revisions без oracle hints. Метрики recall@1, false-value rate, bytes/fact, write amplification, p95/crash recovery. **Kill:** заданный recall требует почти полной истории и total system хуже recurrent+retrieval/GQA control.

### 14.9. P1 — разреженная/paged/adaptive ёмкость

Sparse node pages по occupancy, adaptive depth/beam/sketch budget и явный state-size slider. Это отказ от строгого fixed-allocation claim в обмен на управляемую ёмкость. Публиковать `quality=facts/state bytes/latency`, worst-case allocation и не скрывать возвращение к `Θ(T)` при полном дереве.

### 14.10. P1 — численно стабильное и наблюдаемое ядро

- segmented scan с настоящим reset;
- mergeable weighted Welford/West moments;
- периодический recentering;
- FP64/compensated critical accumulators;
- condition/fallback/RSS-clamp/saturation counters;
- `valid_mask` отдельно от write strength;
- state/model/config/archive generation fingerprints.

Это базовые функции безопасности корректности, а не опциональные улучшения.

### 14.11. P1 — SHRF compiler и fused kernel stack

Fused projections/routing/scan/moment update, register-resident batched small solves, node tiling, CUDA graphs recurrent decode, selective FP64, bounded autograd workspace, C++/CUDA/Triton backend и profile-guided specialization по shape.

Incrementalinverse/Cholesky updates исследовать как отдельную модель с parity; centering/decay/ridge/shrinkage не должны молча измениться. **Kill:** после двух серьёзных kernel iterations нет кратного собственного ускорения и полный качественный decoder остаётся хуже baseline в целевом Pareto.

### 14.12. P1 — branchable recurrent cache и serving primitives

Copy-on-write base + touched-node delta/undo; операции fork/reorder/rollback/save_prefix/restore_prefix/remove_finished; session persistence и prefix sharing. Это позволит beam/speculative decoding и continuous batching использовать compact state как преимущество, а не копировать полный heap.

**Test:** accepted/rejected speculative suffix против full recompute, beam reorder, crash restore и archive epoch consistency. **Kill:** стоимость fork/rollback уничтожает decode advantage против paged KV.

### 14.13. P1 — long-credit training

Auxiliary read/write losses, oracle masks только как diagnostic, hindsight credit/replay, контролируемые exact-gradient окна и сравнение chunk sizes при одинаковом compute. Метрика — реальный градиент/utility записи для будущего чтения и качество после отключения local shortcut.

**Kill:** truncated/assisted objectives не улучшают long-range recall без потери natural LM quality и wall-clock efficiency.

### 14.14. P1 — инструментально проверяемый reasoning

Decoder должен порождать typed plan/tool calls; Decimal/исполнитель/проверяющие модули выполняют операции. WORK получает исполнимую semantics; train имеет отдельные rewards/losses за evidence, шаги, FINAL и tool selection. Метрики разделяют parser, tool coverage, tool correctness, reasoning validity и end-to-end.

### 14.15. P2 — typed multimodal memory

Ключи `(modality, entity, time, confidence)`, отдельные projections, pretrained/OCR features и multi-resolution. SHRF сжимает повторяющиеся видео/сенсорные состояния, exact tier хранит редкие визуальные идентификаторы.

**Сначала:** повторяющийся фон+редкие объекты в 10k+ кадров и text queries; controls blind/no-image/swapped-image/simple visual retrieval. Не начинать с дорогого 500M ChartQA.

### 14.16. P2 — action-conditioned continual/RL memory

Записи `(observation, action, reward, episode_id, policy_version)` для MemoryGym/key-door POMDP с delayed reward и changing rules. Сравнить GRU, attention, delta memory, SHRF и SHRF+episodic на 10 seeds при равных environment interactions.

Отдельный блокер: при online изменении weights stale memory нельзя молча продолжать; нужны replay/versioning/reset policies. **Kill:** нет return/sample-efficiency прироста или выигрыш исчезает в wall-clock учёте.

### 14.17. P1 — ecosystem как часть научного результата

Стабильный config/state schema, safetensors, native wheels, HF adapter, vLLM backend после cache primitives, official C header, model/data cards, reproducible manifests, CI и однокомандные external reproduction recipes. Это не косметика: современные конкуренты уже имеют kernels/checkpoints/serving integrations, и без них независимое подтверждение маловероятно.

## 15. Тесты и воспроизводимость: фактические запуски и слепые зоны

### 15.1. Фактически выполненные проверки

| Проверка | Результат |
|---|---|
| `python -m pytest -q -p no:cacheprovider` | **55 passed, 8,39 s**, без skip/fail |
| `python -m unittest discover -s tests -v` | **30 passed**, но пропускает 25 pytest-style тестов |
| `cargo test --manifest-path rust/shrf-core/Cargo.toml` | **6 passed** |
| `python -m ruff check .` | **All checks passed** |
| `python -m experiments.demo` | 255/255 projected writes восстановлены; sketch 22 848→6 720 байт |
| Numeric probes с перехватом записи | Совпали с опубликованными MSE/shrinkage значениями |
| CUDA `run_all --steps 2 --batch 2` | Все пять задач завершились с accuracy около chance; это smoke, не reproduction 100% |
| Ручная CUDA parity | Parallel↔recurrent max error 1,31e-6; full↔chunked 2,15e-6; CPU FP64↔CUDA FP32 1,08e-6 |
| Повтор CUDA backward defaults | Не bitwise-equal, max gradient delta 5,03e-8 |
| Deterministic CUDA + `CUBLAS_WORKSPACE_CONFIG=:4096:8` | Outputs и gradients bitwise-equal |
| Exploratory native differential, 160 configs × prefill/step | 320/320 проходов при заданных tolerances; adversarial shrinkage дефект из раздела 11 требует отдельного regression |
| Core профильный аудит | 24 профильных теста; arithmetic randomized на 20 000 пар; lag/decay/depth/sketch smoke |

Полные 160-step experiments, опубликованные 128k/1M quality runs и distributed не повторялись. Зелёные unit tests означают работоспособность текущих oracle checks, а не отсутствие выявленных adversarial defects.

### 15.2. Документированная команда даёт ложное ощущение полного прогона

`docs/REPRODUCING.md:8` предписывает unittest и выполняет только 30 из 55 тестов, пропуская arithmetic, decoder, corpus, reasoning и curriculum free pytest functions. `requirements.txt` не включает pytest, хотя README отдельно предлагает установить его. Native test может silently skip при отсутствии DLL.

**Исправление:** канонический `python -m pytest`; dev dependencies; unexpected skip запрещает CI; native mandatory job; тестирование установленного wheel, а не только checkout через `pythonpath`.

### 15.3. Нет независимой property/golden/state-machine инфраструктуры

Нет Hypothesis/property suites, golden outputs для routing/ABI/tokenizer/checkpoint/serialization, tape state machines, mutation testing и coverage CI. Parallel и recurrent используют общие primitives, поэтому их parity не заменяет независимую FP64 naive реализацию. Arithmetic fixture напрямую заполняет transition table из тех же transition examples, обходя реальную сертификацию learned DigitCell. School exam генерируется той же грамматикой, что train.

`test_corpus_100m` почти полностью использует synthetic monkeypatch sources и не проверяет реальный Parquet/JSONL pipeline целиком. Именно поэтому 55 зелёных тестов сосуществуют с `--direct-math` blocker.

### 15.4. Synthetic harness сам не проверен достаточно

Нужны инварианты однозначной query→target связи, непересечения slots/bindings, mask/vocab correctness, corrupted-target chance control и exact/oracle upper bound. Подтверждённый дефект: `experiments/run_all.py:52-55` не передаёт `oracle=args.oracle_writes` в decoy evaluation, хотя distance/stress получают его, поэтому decoy rows несопоставимы с остальным oracle run.

`harness.py:96-100` также нуждается в empty-mask/zero-division schema test. Нельзя доверять 100% accuracy только потому, что harness и model написаны в одном проекте.

### 15.5. RNG, determinism и incomplete run manifests

Model initialization/training batches/eval projection/corruption используют связанные global RNG streams и не гарантируют paired episodes между моделями и rank conditions. `run_all.py` не записывает полные versions/source/native hashes/deterministic flags. Defaults CUDA не bitwise deterministic без соответствующих настроек.

`results/experiments_seed73.json` содержит `detach_chunks=true`, тогда как текущий default false; без source revision нельзя установить соответствие artifact. `run_all.py:60-61` перезаписывает JSON после каждой задачи без completion status/atomic final manifest, и interrupted run внешне выглядит завершённым.

**Исправление:** именованные независимые RNG streams, per-episode seeds, deterministic profile, `status=complete/partial`, immutable final manifests и сохранение каждого failing raw case.

### 15.6. P0/P1 недостающие тесты

- Независимый naive FP64 `O(T²)` layer oracle для shapes/lag/sketch/shrinkage/beam/decay/context/batch/chunks/masks и gradients.
- Scan property suite с adversarial offsets, repeated/empty/singleton groups, CPU/CUDA и backward.
- Rust config/stream/FFI fuzz, near-empty nodes, hard routing, partial failure/retry и concurrency.
- Ridge adversarial numerics: singular Gram, drift, tiny mass/zero weights/fallback gradients/NaN policy.
- Tape model-based replay, corrupted DB/WAL restart/multiprocess и crash consistency.
- Exact consolidation moments против FP64 oracle после нескольких eviction cycles.
- Uninterrupted training ≡ checkpoint/resume по weights/optimizer/scaler/RNG/sampler/final metrics.
- Полный CLI prepare для direct-math и oracle propagation/decoy schemas.
- CUDA FP32/FP64/autocast FP16/BF16/TF32 on/off/long chunks/OOM.
- Golden backend/ABI artifacts и обязательные Windows/Linux/macOS release tests.
- Padded/unpadded decoder logits+state+continuation equivalence.
- Unicode/malformed token/deep AST/resource-limit fuzz.
- Distributed single-rank↔2/4-rank loss/gradient/sampler/accumulation/resume parity после введения distributed.
- Часы streaming soak с consolidation/checkpoint/reopen, память/SQLite growth, p95/p99 и sanitizers.

### 15.7. План валидации уровня foundation model

1. Зафиксировать trusted pytest/CI/environment/source/data/checkpoint baseline и independent oracle.
2. Ночные randomized differential/fuzz suites с failing seeds и minimized repro cases.
3. Проверить benchmark через shuffled-target negative controls и oracle/exact upper bounds до выводов о качестве.
4. Paired RNG, per-episode predictions, cluster bootstrap и training-seed CI.
5. Модели при iso-params/tokens/FLOPs и отдельно wall-clock/cost, заранее заданные primary/non-inferiority metrics.
6. Natural books/repositories, тысячи фактов, same-key updates, semantic distractors, multi-hop и cold retrieval.
7. Data governance и нетронутый final test.
8. Полный systems/release/safety gate перед заявлением общего assistant.

## 16. Приоритетная дорожная карта

### Этап A — восстановить доверие к текущему коду и результатам

**Сначала, до новых large runs:**

1. Исправить segmented scan; `--direct-math`; Rust shrinkage; C ABI overflow/aliasing; config min_support/load_balance; bench counts.
2. Разделить `valid_mask`/`write_weight`; исправить cold decay/limit semantics и consolidate state compatibility.
3. Ввести model/state/archive epochs и defined partial-prefill/retry contracts; запретить stale state после weight updates.
4. Убрать GSM8K/ChartQA test из checkpoint selection; создать development и новый frozen final test.
5. Восстановить seed-37/CPU raw provenance или заменить публичные таблицы воспроизводимыми данными; синхронизировать FLOP accounting.
6. Полный pytest/CI, source canonical commit, лицензии и manifests; не выпускать архивы старой версии как актуальные.

**Gate:** все новые adversarial regressions проходят; CLI prepare/train smoke работает; full resume parity; raw claims имеют source hashes; нет test-selected best.

### Этап B — доказать или опровергнуть ценность ядра до масштабирования

Создать adversarial capacity battery: arbitrary bindings сверх leaf basis, same-key revision/recency, n-е occurrence, перестановки, multi-hop, deep soft path mass, routing ties, semantic collisions и saturation по числу фактов.

На одном backbone выполнить:

- pure SHRF/local-only/local+SHRF/gated;
- physical forest/local disable и fixed/open gates;
- routing/sketch/shrinkage/no-binding ablations;
- GQA/MLA, KDA/GDN, Mamba, linear/delta, best hybrid;
- SHRF+exact heterogeneous prototype после baseline.

Публиковать capacity/error против `D,B,m,r,q,occupancy,π,λ,ridge`, не только accuracy длины.

**Gate:** forest даёт заранее заданный статистически значимый вклад над local и хотя бы один уникальный Pareto/quality режим относительно сильного recurrent control. Если вклад только в простом synthetic, перейти к niche memory/hybrid, не запускать 7B.

### Этап C — убедительный минимальный natural LM эксперимент

Один tokenizer/data order, document-level dedup и нетронутый test; полноценный pretrain corpus вместо 560 SFT rows. Сначала реальный 100M baseline при достаточном token budget, затем 400M как решающий token-matched эксперимент. Добавить FDA/SWDE/MQAR/RULER-style и natural rare-fact задачи.

Раздельно сравнить iso-parameters, iso-tokens, iso-training-FLOPs и iso-wall-clock. Подобрать LR/schedule каждой архитектуры на development. Сохранить all raw predictions и source/config hashes.

**Gate:** parity или преимущество в заранее заданных общих LM метриках без катастрофического провала retrieval/order и доказанный вклад forest. Негативный результат публикуется как граница применимости, а не скрывается дополнительными needles.

### Этап D — системное co-design

Провести профилирование до выбора kernels: solves/sorts/memory traffic/Python/FFI. Построить fused kernels, segmented numerics, batched small solves и branchable cache. Ввести streaming archive materialized checkpoints, bounded maintenance и async retrieval только если архив даёт качество.

Запустить end-to-end quality-matched LM systems benchmark против optimized GQA/KDA/Mamba: prefill/decode/training, batch 1/8/32, hot+cold memory, p95/p99, fork/rollback, cold start и crash recovery.

**Gate:** после двух серьёзных kernel iterations кратное собственное ускорение и конкурентный полный Pareto при одинаковом качестве. Если roofline показывает непреодолимый solve overhead, прекратить claims compute advantage.

### Этап E — масштабирование и экосистема

Только после A–D: 100M→300M→400M→1B interpolation, distributed training/sharded checkpoints, новый tokenizer, streaming datasets, stable config/state schema, native wheels и HF/vLLM adapters. 7B рассматривать лишь при повторяемом положительном 1B result и экономически оправданном полном бюджете.

Multimodal/RL/agency начинать с малых falsification experiments после доказанного текста, а не параллельно раздувать claims.

**Gate:** независимое внешнее reproduction одного релиза и хотя бы одна задача, где SHRF объективно предпочтительнее сильного baseline по заранее выбранному полному качеству/памяти/latency бюджету.

## 17. Критерии возможного «прорыва» и условия остановки

### 17.1. Минимальный набор для сильной научной публикации

1. Новая и корректно определённая online-regression/heterogeneous memory.
2. Аналитические capacity limitations и не только asymptotic преимущество.
3. Убедительный natural LM + adversarial retrieval результат с несколькими seeds.
4. Абляции доказывают, что выигрыш исходит именно из предложенного механизма.
5. Полный systems benchmark против optimized architectures.
6. Открытые код/config/data manifests/models и независимое reproduction.

Дополнительный 1M needle, одна новая диаграмма или 500M параметров на двух updates не заменяют эти пункты.

### 17.2. Минимальный набор для replacement claim в конкретном классе моделей

- Parity/non-inferiority общего качества в заранее заданном наборе.
- Отсутствие критического провала exact copy/order/revision/multi-hop.
- Преимущество по полному decode/prefill memory и latency при качественно matched checkpoints.
- Поддержка основных алгоритмов inference и стабильная serving/serialization.
- Результаты воспроизводятся на нескольких масштабах и независимой командой.

Формулировка всегда ограничивается моделями/задачами/hardware, а не «заменяет attention везде».

### 17.3. Когда остановить универсальную линию

- Physical zero-SHRF не меняет заранее выбранные качественные метрики на нескольких seeds и natural workloads.
- Oracle routing не помогает, расширение basis/value rank не помогает, а interference растёт неприемлемо.
- Exact tier выполняет почти всю полезную работу и более простой exact/local/recurrent baseline доминирует при равном полном бюджете.
- После серьёзных kernel iterations полный systems Pareto остаётся хуже GQA/KDA/Mamba.
- Положительный эффект не переносится из same-generator synthetic в новые natural документы.
- 400M/1B не улучшает меньший baseline при учёте полного training compute.

Остановка универсальной гипотезы не обязана уничтожать проект: SHRF может остаться полезным statistical cache, online regression primitive или специальным memory tier.

## 18. Финальный вывод и ближайшие действия

### Финальный вывод

SHRF уже заслуживает исследования как нетривиальная causal regression memory: формализм и базовая реализация содержательны, обычные тесты зелёные, а synthetic recall демонстрирует реальную обучаемость отдельного механизма. Но текущий проект **не готов лечь в основу всех ИИ**, не заменяет GQA/KDA/Mamba по доказанному качеству и не имеет системного преимущества уровня production. FDA прежде всего следует добавить как benchmark, если подразумевается based-fda.

Главный потенциал — не «бесплатная неограниченная память», а хорошо спроектированная **иерархическая система**, где регрессионные summaries сжимают избыточный мир, temporal/delta механизмы отслеживают состояние, а exact episodic store хранит то, что принципиально нельзя сжать без потерь. Проект может стать важным, если докажет свою нишу через отрицательно устойчивые эксперименты и честный полный бюджет. Гарантировать сенсацию невозможно.

### Первые 12 конкретных задач в порядке выполнения

1. Исправить segmented scan numeric reset и добавить adversarial regression.
2. Починить `--direct-math` end-to-end и запретить test-based checkpoint selection.
3. Исправить Rust shrinkage parity и C ABI config/alias safety.
4. Исправить padding/valid mask и cold decay recovery; добавить equivalence tests.
5. Восстановить/удалить неподтверждённые seed-37 и CPU таблицы; исправить FLOP calculator.
6. Зафиксировать один canonical source revision, license, CI и полный pytest.
7. Сделать независимый FP64 oracle и property/fuzz suites для layer/scan/tape/native.
8. Провести same-checkpoint forest/local ablation и capacity/order/revision battery.
9. Добавить exact episodic control, oracle routing и измерить, где находится настоящий bottleneck.
10. Реализовать самый простой heterogeneous SHRF+exact/latest-value prototype и сравнить при равном полном бюджете.
11. Провести настоящий natural 100M→400M matched experiment с GQA/KDA/GDN/Mamba и FDA/MQAR.
12. Инвестировать в fused kernels/branchable cache только после положительного качественного gate; затем выпустить воспроизводимый релиз с моделями и запросить независимое reproduction.

Если эта последовательность даст отрицательный результат на этапе 8–11, это будет научно полезный ответ и защитит проект от бесполезных 7B-затрат. Если положительный — у SHRF появится реальная, а не декларативная основа для масштабирования.

## 19. Статус после исправительного прохода

### Реализованные исправления

- Segmented scan заменён дифференцируемым Hillis–Steele алгоритмом с остановкой переносов на границах; adversarial large-prefix, randomized backward CPU/CUDA проверки добавлены.
- Конфигурация валидирует finite/nonnegative `load_balance_weight` и целый `min_support>=1`; добавлены soft split gain и Kish ESS.
- `valid_mask` отделён от `write_weight` в layer, decoder и integration. Padding не изменяет state/origins/clocks/tape/local FIR; continuation и masked checkpointing проверены. Lazy decay clocks сравниваются по логическим моментам, а не по произвольному внутреннему checkpoint time.
- Cold recovery учитывает age при decay; consolidation валидирует state и потоково восстанавливает sketch блоками с FP64-накоплением.
- Tape проверяет BLOB structure/resource bounds, имеет `exact/earliest/latest` recovery и truncation metadata, отклоняет uncommitted checkpoint serialization.
- Rust повторяет tiny-mass PyTorch shrinkage, использует checked sizing/fallible allocations с лимитом 512 MiB и усиленные pointer-overlap contracts. Python exposes structured partial-prefill error и безопасные caller-owned APIs.
- `direct-math`, ChartQA/GSM8K selection leakage, глобальная gradient accumulation normalization, final resume/export и scheduler/BF16 options исправлены. Reasoning получил stratified exam, sampling caps, raw predictions, provenance и полный dialogue ancestry.
- Harness имеет paired RNG streams с явным legacy mode, episode outputs, empty-mask semantics, atomic `partial/complete` manifests и согласованный decoy oracle.
- Публичные seed-37/CPU claims приведены к имеющимся raw artifacts; 100M/500M и Replay корректно маркированы по реальному статусу. FLOP docs теперь явно используют фактическую Cholesky convention.
- Добавлены самостоятельные `shrf.episodic` exact versioned tier и correctness-first `shrf.cache` RecurrentCache. Они ещё **не интегрированы в единый обученный SHRF-H decoder** и не доказывают преимущество над baseline.
- Добавлен CI для полного pytest, обязательной native job, Cargo, Ruff и clean wheel/sdist installation.

### Фактические интеграционные проверки

- `SHRF_NATIVE_CI=1 python -m pytest -q -p no:cacheprovider`: **209 passed, 159 subtests passed**.
- `cargo test --locked`: **11/11 passed**; debug и release suites запускались исполнителями исправлений.
- `cargo clippy --locked --all-targets -- -D warnings`, `cargo fmt -- --check`: passed.
- `python -m ruff check .`: passed.
- Native release build, adversarial native regressions и benchmark smoke: passed. Benchmark сохраняет raw timings, DLL/source hashes и environment manifest.
- `python -m experiments.demo`: 255/255 projected writes восстановлены после reopen.
- Wheel собран через isolated build и установлен в отдельный venv; import из установленного wheel вне checkout подтверждён.

### Что сознательно не закрыто

Исправления тестов и кода не создают недостающие научные доказательства. По-прежнему не выполнены matched natural LM 100M→400M→1B, GQA/KDA/GDN/Mamba equal-budget experiments, независимое external reproduction, production GPU kernels, полная atomicity SQLite+tensor state и immutable tape high-watermark. Новый reasoning protocol требует новых результатов; старые scores нельзя автоматически переносить на изменённый код. Не выбрана лицензия и не создан canonical git release commit: это требует явного решения владельца и не выполнялось автоматически.

Следовательно, инженерный regression gate сейчас зелёный, но статус «все исследовательские цели достигнуты на 100%» был бы неверным. Следующий приоритет — интеграция и ablation heterogeneous memory, затем строгий natural LM и полный systems benchmark.

## 20. Обновление по SHRF Vision

- [Архитектура в README](README.md#architecture) показывает общий декодер для текста и префикса изображения. Вариант Vision содержит 499 762 740 параметров и инициализирован расширением весов SHRF 100M.
- Двухшаговый тест проверил обучение, возобновление и загрузку весов для инференса. Последний видимый шаг отдельного прогона Colab T4 — 50 из 10 000. Подтверждённый чекпоинт на Drive соответствует шагу 5. [Журнал статуса и команды](docs/DISTILLATION.md).
- Резервирование состояния обучения поддерживает файловые системы без hard link. Если копирование прерывается, предыдущий файл для возобновления сохраняется.
- Открыты полная оценка качества Vision, сравнение с учителями на общих заданиях, контроль ChartQA без изображения и независимые сравнения языковых моделей при равном бюджете. [Сводка измерений](RESULTS.md#decoder-training-status).

---

## 21. Полный математический, системный и Rust-аудит (Декабрь 2026) и верифицированный статус исправлений (Волна 4 / `v6`)

В декабре 2026 года поверх коммита `bf747bd` (включающего `SHRF-Omega v3`, `hybrid_v3`, нативный стек `shrf-core` и эксперимент `SHRF-350M`) был проведён независимый пятиосевой технический аудит всей кодовой базы: (1) математика, численная стабильность, автоград и функции потерь; (2) производительность CUDA-ядер, CUDA-графов и профилирование GPU; (3) архитектурные потолки в сравнении с SOTA (GQA, Gated DeltaNet, Mamba-2, LFM2); (4) токенизатор, пайплайн данных, DDP/возобновление обучения и экспорт; (5) безопасность памяти, FFI, квантизация и HTTP/SSE-сервер в нативном Rust `shrf-core`.

Ниже зафиксирован верифицированный статус закрытых дефектов (`shrf_delta_cuda_v6_audit` + `shrf-core` v6), замеры «ДО → ПОСЛЕ» и честный список открытых научных и инженерных шлюзов.

### 21.1. Реестр закрытых дефектов Волны 4 (P0 / P1 / Perf / Rust F-01..F-26)

| Категория и ID | Модуль | Подтверждённый сбой ДО Волны 4 | Реализованное исправление | Верифицированный статус ПОСЛЕ |
|---|---|---|---|---|
| **P0-1** FP16 Chunked CE / KL | `shrf/decoder.py` | Умножение на `g_scale` до FP16 GEMM → subnormal underflow (`V=32k, N=2048` CE `cos=0.691, rel_err=1.028`; KL `cos=0.496, rel_err=0.985`) и `Inf/NaN` при `GradScaler=65536, N=1` | Вынесение `g_scale` и поблочного масштаба `chunk_scale` за пределы FP16 GEMM в FP32-аккумулятор | **ЗАКРЫТО**: CE `cos=0.999999, rel_err=2e-4`; KL `cos=0.999999, rel_err=3.62e-4` (нативный FP16 `0.035021` vs теоретический пол IEEE-754 `0.035019`); `GradScaler=65536` конечен |
| **P0-2** Aux-Loss-Free Routing | `shrf/delta.py`, `shrf/integration.py` | In-place `a_rbias.add_()` / `router_bias.add_()` в `forward()` при `checkpoint_blocks=True` → `a_route.grad cos=+0.0108, rel_L2=1.4901`, `CheckpointError` в `SwiGLUMoE`, рассинхронизация DDP `0.200` | `checkpoint_phase()` + отложенный post-backward callback (`_execution_engine.queue_callback`) + `sync_aux_free_load` (`dist.all_reduce`) + zero-centering | **ЗАКРЫТО**: точное совпадение градиентов с `ckpt=False`, `0` `CheckpointError`, `ddp_diff = 0.00e+00` |
| **P0-3** RoPE × Per-Channel Decay | `shrf/delta.py`, `shrf/_cuda_ops.py`, `omega.rs` | Монотонный `linspace(-2.0, 5.5)` нарушает коммутацию с half-RoPE: `|a-b|/(a+b)=1.000`, разброс скалярного произведения `0.0837` (лаг 10) / `0.0391` (лаг 20) | Комплексно-парная связка $\alpha_i = \alpha_{i+r/2} = \sigma(\tfrac{1}{2}(z_i + z_{i+r/2}))$ сквозь Python, CUDA `delta_t1_prep_kernel` и Rust `omega.rs` | **ЗАКРЫТО**: инвариантность сдвига восстановлена — разброс **`1.86e-8`** (лаг 10) / **`7.45e-9`** (лаг 20) |
| **P0-4 / P1** `EpisodicBridge` & `use_cache` | `shrf/decoder.py`, `shrf/hf.py` | Чанковый prefill терял `prior_writes` в FIFO (`1.851` расхождение логитов), дубликаты ключей расходились на `1.239`, `use_cache=True` сбрасывал `row_episodic` (`1.376`), нулевой `ep_out` + жёсткий порог `>=0.5` давали мёртвый гейт (`grad=0`) | Сквозной счётчик `prior_writes` FIFO, sequence-tagged паритет дубликатов, сохранение `row_episodic` в `SHRFForCausalLM`, `ep_out ~ N(0, 1e-3)` + STE-гейт | **ЗАКРЫТО**: точный паритет prefill / chunked-prefill / decode (`diff = 0.0`), ненулевые градиенты всех 7 параметров |
| **P0-5** Inference-Tensor Crash | `shrf/attention.py`, `shrf/delta.py` | `prefill()` под `@inference_mode` → последующий `no_grad()` шаг падал на in-place обновлении кэша | Безопасный detach/clone non-inference state при выходе из `inference_mode` | **ЗАКРЫТО**: все сценарии `inference_mode → no_grad` зелёные |
| **P1-1 / P2** WY `T_inv` & RoPE Phase | `shrf/delta.py`, `shrf/_cuda_ops.py`, `shrf/attention.py` | $\kappa_2(L)=\Theta(C^2)$ (`1660` при $C=32, \beta=2.0$) давало дрейф состояния `0.881` на $T=16{,}384$; FP32 RoPE на $10^6$ дрейфовал на `2.92e-2 рад` | FP64-инверсия $32\times 32$ `T_inv` в chunkwise WY; FP64-фаза в `RotaryEmbedding` | **ЗАКРЫТО**: ошибка WY на `16K` снижена в **527×** (`0.881 → 1.67e-3`); фаза RoPE на `10^6` точнее в **122 000×** (`2.38e-7`) |
| **Perf #1–#8** GPU Kernels & CUDA Graphs | `shrf/_cuda_ops.py`, `shrf/attention.py`, `shrf/hf.py`, `shrf/delta.py` | Серийный KV-скан GQA (`10.8 tok/s` на 8K), избыточный `kv_cap`, отключение CUDA Graph на left-padding и раннем EOS, 67 хост-синхронизаций, 4.4× регрессия `gated_local` AMP, 3 граф-брейка `torch.compile` | Split-KV FlashDecoding v6 (`shrf_delta_cuda_v6_audit`), сжатый `kv_cap` (`-48.4%`), left-pad + hoisted `MaskPlan` + device-only EOS в CUDA Graph, фикс AMP `gated_local`/GQA, SM-aware WY scan, `_w_cat_cache`, `_binding_tensor_dicts`, `_cfg_stamp` | **ЗАКРЫТО**: **12.1–12.5×** GQA 8K, **9.06×** left-pad 8K, **4.33–4.71×** hybrid 8K, **~4.09×** `B=4` early-EOS (`67→5` syncs), **4.78×** `gated_local` AMP, **`3→0`** compile breaks |
| **T-3 / T-4 / T-5 / T-6** Токенизатор, данные, обучение | `shrf/tokenizer.py`, `shrf/data.py`, `shrf/convert.py`, `shrf/distill.py`, `experiments/*.py` | Подмена спецтокенов в `UniversalTokenizer`, лишние пробелы Metaspace / удаление OOV / сломанный `\p{C}` в `_ByteLevelBPEBackend`, потеря курсора воркеров `BinaryMmapIterableDataset`, повтор потоков с нуля и потеря ответов при SFT-упаковке в `train_shrf_350m_own.py`, weight decay на norm/bias в 4 скриптах | `allow_special=False`, `is_first` в Metaspace, `C`-категория, регистронезависимые сокращения, OOV-обработка; worker-независимый `state_dict()` в `BinaryMmapIterableDataset`; полный RNG/cursor resume, lossless carry-over SFT-упаковка и точное token-weighted grad-accum в `train_shrf_350m_own.py`; цельноголовый SVD-warmstart | **ЗАКРЫТО**: верифицировано целевыми тестами (`tests/test_audit_comprehensive_fixes.py`) |
| **P-1 / P-2** DDP, GGUF, HF, Export | `shrf/export.py`, `shrf/hf.py`, `shrf/hf_adapter.py`, `experiments/train_100m.py`, `math_sft.py` | Краш DDP с `vision=True` / `SwiGLUMoE`; в GGUF нет `merges`, квантизация `o_norm`/`a_route` в Q8_0 и silent overflow; конфликт префикса `"model."` между `SHRFForCausalLM` и `SHRFHFForCausalLM`; тихое отбрасывание episodic в stateful TS | Автодетект `find_unused_parameters` для vision/MoE; GGUF overflow→F32, F32-исключения для `o_norm`/`a_route`, запись `tokenizer.ggml.merges` и EOF/bounds проверки; двунаправленный `"model."` маппинг + потоковый `save_safetensors_file` + guard `logits_to_keep`; явный `ValueError` для episodic в stateful TS | **ЗАКРЫТО**: сквозные round-trip и DDP-проверки пройдены |
| **Rust F-01..F-26** `shrf-core` v6 & FFI | `rust/shrf-core/src/*.rs`, `shrf/rust_backend.py` | 0/66 `catch_unwind` (5 воспроизводимых abort `0xC0000409`), NULL-write UB в `episodic.rs`, отсутствие `isize::MAX`/aliasing проверок, краш на 0-элементных тензорах, потеря `SwiGLUMoE` `router_bias`/`shared_expert` (`cos=0.844`), $O(L^2)$ BPE, 34 ms `export_bank`, `Mutex`-блокировка SSE в `shrf-serve`, DoS-предаллокация HTTP, расхождение пресетов `loader.rs` | Новый модуль `ffi.rs` (`71` `extern "C"` экспорт в v6: `64` `ffi_guard!` + `7` const ABI getters + `valid_span`/`disjoint`/`try_reserve_exact`), bulk C-ABI `export_bank`/`get_latest_batch`, $O(L\log L)$ DLL+heap BPE, zero-alloc `step_into`, промоушен рекуррентных проекций в `Q8_0` внутри `Q4_0`, полная поддержка `SwiGLUMoE`, `mpsc::sync_channel` в `shrf-serve` + инкрементальный HTTP-парсер, синхронизация `loader.rs` | **ЗАКРЫТО**: `50/50` Rust tests, `0` clippy warnings, **695×** `export_bank`, **123–1600×** BPE, Q4_0 медианный `cos=0.995` (`20/20 > 0.985`), `SwiGLUMoE` `max_abs=2.77e-6` |

### 21.2. Верифицированные замеры «ДО → ПОСЛЕ» (Волна 4: GTX 1650 `v5 → v6` и Rust `shrf-core` v6)

| Метрика / Сценарий | ДО (`bf747bd` / `v5`) | ПОСЛЕ (Волна 4 / `v6`) | Изменение |
|---|---:|---:|---:|
| `70m_gqa` `B=1, ctx=8192` CUDA Graph decode (`FP16-AMP`) | `92.56 ms` (`10.8 tok/s`, KV `96.0 MB`) | **`7.64 ms`** (`130.8`, лучш. `134.7 tok/s`, KV `49.5 MB`) | **12.11–12.47×** (`-48.4%` KV) |
| `70m_hybrid_v3` `B=1, ctx=8192` Left-Padded CG decode | `48.58 ms` (`20.6 tok/s`, `CG=No`) | **`5.36 ms`** (`186.5 tok/s`, `CG=Yes`) | **9.06×** (prefill **2.50×**) |
| `70m_hybrid_v3` `B=1, ctx=8192` CG decode | `26.84 ms` (`37.3 tok/s`) | **`6.21 ms`** (`161.2`, лучш. `175.6 tok/s`) | **4.33–4.71×** |
| `70m_hybrid_v3` `B=4, ctx=512` Early-EOS (row 0 @ step 8) | `~41.8 ms` (`~95.8 tok/s`, CG сбрасывался) | **`10.22 ms`** (`391.6 tok/s`, `CG=Yes`) | **~4.09×** (`67 → 5` syncs) |
| `gated_local` `1L d=512` AMP Fwd+Bwd (`T=512 / 8192`) | `10.87 / 163.78 ms` | **`2.67 / 34.23 ms`** | **4.07× / 4.78×** |
| `70m_hybrid_v3` полное обучение `FP16-AMP, ckpt=True, T=8192` | `7,736 ms` (`1,059 tok/s`, MFU `18.25%`) | **`6,885 ms`** (`1,190 tok/s`, MFU `20.50%`) | **1.12×** (штраф AMP `29.4%→4.4%`) |
| `SHRFDeltaLayer` строгий `torch._dynamo.explain` | `3` graph breaks (`4` графа) | **`0` graph breaks (`1` граф)** | **3 → 0 breaks** |
| `RustEpisodicTier(256×64).export_bank` / `nearest(k=5)` | `34.33 ms` / `601.9 µs` | **`0.0494 ms`** / **`266.9 µs`** | **694.9× / 2.26×** |
| `RustBpeTokenizer` (512-символьная цепочка слияний) | `24.17`–`140+ ms` | **`0.196 ms` cold / `0.015 ms` warm** | **123–1600×+** |
| `RustOmega step_into` (`omega_v2` / `omega_v3`, `d=512`) | `51.88 µs` / `272.53 µs` | **`37.49 µs`** / **`117.25 µs`** | **1.38× / 2.32×** |
| `RustDecoderEngine Q4_0` точность логитов (20 сидов) | `cos = 0.939` (legacy) | **медиана `0.995`, мин `0.986` (`20/20 > 0.985`)** | `+0.056` cosine |

### 21.3. Архитектурные потолки `omega_v3`, сравнение с SOTA и опциональный редизайн `SHRF-Omega v4`

Аудит направления 3a математически показал, почему базовый `omega_v3` уступает Gated DeltaNet (Yang et al., 2025), Mamba-2 (Dao & Gu, 2024) и гибридам уровня LFM2 на длинном NIAH, копировании и отслеживании сложных состояний:
1. **Горизонт затухания 170 токенов и затухание градиента сигмоиды:** `s_alpha.bias = linspace(-2.0, 5.5)` задаёт максимальный начальный период полураспада всего `170.0` токенов (удержание на $T=4096$ равно `5.56e-8`), а дообучение до горизонта `16K` упирается в $\sigma'(10.07) = 4.23\times 10^{-5}$.
2. **Ранг-1 отражения Хаусхолдера не покрывают $C_4 / S_5$:** один вещественный переход $I - \beta k k^\top$ имеет вещественный спектр ($\det = -1$ при $\beta=2$), решая Mod-2 (`99.8–100%`), но оставаясь на уровне случайного угадывания (`25.5%`) на хвосте Mod-4.
3. **Знаковая линейная проекция `a_surprise`:** по линейности подавляет `49.1%` изотропных векторов ошибки предсказания, закрывая гейт записи именно при максимальном удивлении.
4. **Неполное покрытие `short_conv` и сужение выхода:** `short_conv(k=4)` применялся только к семантическим `sq, sk` (без `sv` и ассоциативной ветви), выходной гейт использовал ослабляющий `sigmoid` вместо `SiLU`, а ёмкость состояния на слое при $d=1024$ (`65.5K–98.3K` float при ширине `0.625–0.75×d`) в `2–4×` меньше, чем у GDN/Mamba-2 (`131K–262K`, `1–2×d`).

В ответ Волна 4 вводит опциональные пресеты **`omega_v4` / `hybrid_v4`** (`omega_v4_defaults`), на 100% обратно совместимые с чекпоинтами `omega_v3`:
- `decay_mode="log_space"`: $\log\alpha_t = -\exp(A_{\log})\,\mathrm{softplus}(W_a x_t + b_{dt})$ с начальными периодами полураспада `[4, 16384]` (без затухания градиента).
- `n_householder=2`: ранг-2 композиция `DeltaProduct` $(I-\beta_2 k_2 k_2^\top)(I-\beta_1 k_1 k_1^\top) \in SO(r_k)$ ($\det = +1$, комплексные собственные значения $e^{\pm i\phi}$).
- `surprise_mode="norm"`: неотрицательный скалярный гейт удивления $\|v_t - \hat{v}_t\|_2$ (устраняет `49.1%` ложного подавления).
- `conv_all_proj=True` (каузальная identity-инициализированная свёртка на `sq, sk, sv, aq, ak, av`) и `output_gate_act="silu"` (`RMSNorm * SiLU(g)`).

### 21.4. Верификационный шлюз Волны 4

- `python -m ruff check .`: **0 errors** по всему репозиторию.
- `SHRF_NATIVE_CI=1 python -m pytest -q --tb=short` (CUDA): **545 passed, 0 failed**.
- `CUDA_VISIBLE_DEVICES="" SHRF_NATIVE_CI=1 python -m pytest -q --tb=short` (CPU): **481 passed, 0 failed**.
- `cargo fmt -- --check`, `cargo clippy --locked --all-targets -- -D warnings`, `cargo test --locked`: **50 passed, 0 failed, 0 warnings**.
- Адверсариальный регрессионный шлюз: **36/36 passed** (`27/27` CPU + `9/9` CUDA).
- Детальные графики и таблицы задокументированы в `docs/assets/wave4-*.png`, [RESULTS.md](RESULTS.md) и обновлённом техническом отчёте [paper/shrf_technical_report.tex](paper/shrf_technical_report.tex).

### 21.5. Что сознательно остаётся открытым (честные шлюзы Волны 5)

Инженерная, численная и FFI-безопасность стека доведены до строго верифицированного уровня, однако следующие научные и масштабируемые шлюзы сознательно **не объявляются закрытыми** и выносятся в Волну 5:
1. **Честные мульти-сид абляции `SHRF-Omega v4` против SOTA на реальных корпусах:** скрипт `experiments/ablation_v3.py` тестировал компактные модели `4L d=128` с асимметрией `CausalLocalMixer` (`local_blocks=4` у `omega` против `0` у `gqa`) и не включал iso-FLOP контрольных прогонов Gated DeltaNet, Mamba-2 и LFM2. Решающий шаг — контролируемое обучение `omega_v4` / `hybrid_v4` против GDN, Mamba-2 и LFM2 на FineWeb-Edu, RULER-128K, BABILong, GSM8K и MMLU-Pro в масштабе $\ge 10\text{B}$ токенов (напомним, что `SHRF-350M` получил `1.887B` токенов = `5.2` ток/параметр, в `3.8×` ниже Chinchilla).
2. **Обучение `100m_hybrid_v3` (`155.71M`) на `T=8192` в бюджете 4 GiB:** на GTX 1650 (`3.80 GiB` лимит) не хватает `68 MiB` — требуется кастомная рекомпутация активаций внутри `_span` backward (сохранение только `proj` вместо ~15 промежуточных FP32-тензоров). На потребительском TU117 (`1/32` FP64) инверсия FP64 `T_inv` добавляет ~8–10% в чистом FP32 (пренебрежимо мало на A100/H100 с `1/2` FP64).
3. **Кластерное масштабирование и высоконагруженный серверинг:** многоузловой PyTorch FSDP2 / Tensor & Context Parallelism (сверх текущего одноузлового DDP), FP8/BF16 Tensor-Core ядра `wy_stage2` для Hopper/Blackwell, continuous batching + PagedAttention (вместо сериализованного `Mutex` на уровне движка в `shrf-serve`), а также стандартизация GGUF/vLLM под экосистему `llama.cpp`.
