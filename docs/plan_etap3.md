# Etap 3: maksymalnie mocny agent VizDoom deathmatch

## Cel

Agent, który gra **jak najlepiej** na skill 3 i 5: więcej zabójstw, a przede wszystkim
częstsze przeżycie do końca epizodu.

## Stan wyjściowy

Najlepszy agent to `dqn/fs4_skill3_cont3` (Double + Dueling DQN, n-step 3, wejście ze stanu
gry, aux loss, ~30 mln klatek douczania). Ewaluacja 100 epizodów:

| Skill | Zabójstwa (przypisane) | Do limitu czasu | Śmierć |
|---|---|---|---|
| 1 | 41,8 | 63% | 37% |
| 3 | 32,8 | 37% | 63% |
| 5 | 24,1 | 17% | 83% |

## Diagnoza: co ogranicza agenta

1. **Przeżycie.** Agent ginie w większości epizodów, a nagroda za przeżycie jest wyłączona
   (`RewardConfig.alive = 0`).
2. **Za mało klatek.** DQN działa na jednym środowisku i wciąż się poprawiał po 10, 20 i
   30 mln klatek. Najmocniejsze agenty VizDoom (F1, IntelAct, Arnold) trenowano na setkach
   milionów klatek z wieloma środowiskami naraz.
3. **Brak pamięci.** Wejście to stos 4 klatek, a wrogowie atakują spoza pola widzenia.
4. **Słaba obsługa broni.** Next/prev to ~2,5% akcji, a ε=0,05 w ewaluacji dorzuca losowe
   przełączenia.
5. **Jeden trening na wariant.** Nie wiemy, które różnice są istotne.

## Strategia

Zebrać szybkie zyski na obecnym agencie, a równolegle zbudować **mocniejszy przepis
treningowy** (wiele środowisk, PPO + LSTM, curriculum, PBT) i trenować go długo.
Każda zmiana ma **bramkę**: wchodzi do przepisu tylko wtedy, gdy poprawia IQM zabójstw
i timeout_rate na skill 3 i 5 (≥3 seedy × 100 ep., 95% CI z bootstrapu).

---

## Faza 1: szybkie zyski bez treningu

- [x] `src/agents/policies.py`: `QPolicyAgent` (ε, maska akcji, ensemble) i `WeaponRule`
- [x] `scripts/evaluate.py`: `--eval-epsilon`, `--mask`, `--weapon-rule`, `--weapon-priority`,
      `--ensemble`, `--checkpoint-path`; siatka wariantów `scripts/eval_policies.sh`,
      tabela `scripts/compare_policies.py`
- [ ] Warianty do sprawdzenia na `cont2` / `cont3`:
  - [ ] ε ∈ {0; 0,01; 0,05}
  - [ ] maska akcji: bez `SELECT_NEXT/PREV_WEAPON`, bez NOOP
  - [ ] reguła broni: auto-wybór najlepszej broni z amunicją, a sieć odpowiada za ruch i strzał
  - [ ] ensemble cont2 + cont3 (średnia Q)
- [ ] Ewaluacja 100 ep. × skill 1/3/5, tabela porównawcza

**Wynik:** nowy najlepszy wynik headline i polityka ewaluacyjna dla kolejnych faz.

## Faza 2: douczanie DQN pod przeżycie (DQN-max)

- [x] `scripts/train.py`: `--config <plik.toml>` oraz `--set dqn.x=… reward.y=…` dla wszystkich
      pól `TrainConfig`, `DQNConfig` i `RewardConfig` (`src/config.py`)
- [x] `scripts/sweep_phase2.sh`: tablica SLURM wariant × seed, a po treningu automatycznie
      ewaluacja `selected.pt` na skill 3 i 5; konfiguracja bazowa w `configs/phase2/base.toml`
- [x] Wybór checkpointu na osobnych seedach walidacyjnych: top 3 z ewaluacji okresowej oraz
      `last.pt` → 50 epizodów na `VALIDATION_SEED` → `selected.pt` + `selection.json`
- [x] Prioritized Experience Replay (`SumTree`, `PrioritizedReplayBuffer`, `dqn.prioritized=true`)
- [x] `scripts/compare_sweep.py`: tabela wariantów z bootstrapem po seedach treningowych
- [ ] Uruchomić sweep (`sbatch scripts/sweep_phase2.sh`, 18 zadań)
- [ ] Warianty (od `cont3`, 3 seedy × 5 mln klatek; `base` = douczanie bez zmian jako kontrola):
  - [ ] `alive` ∈ {0,0005; 0,001}
  - [ ] `death = -3`, większe `health_gained`
  - [ ] γ = 0,995
  - [ ] PER + n-step 5
  - [ ] bez akcji przełączania broni + reguła broni z fazy 1
- [ ] Połączenie zwycięskich zmian → **DQN-max**

**Wynik:** mocniejszy DQN, który zabezpiecza wynik, jeśli faza 3 się nie powiedzie.

## Faza 3: nowy przepis PPO + LSTM (tu powinien być duży skok)

- [x] `src/vec_env.py`: gry ViZDoom w osobnych procesach (`SubprocVecEnv`), w każdej
      preprocessing, cechy stanu gry, cele aux, kształtowanie nagrody i auto-reset
- [x] `src/agents/ppo/`: sieć (encoder i MLP cech jak w DQN, warstwa 512, **LSTM 256**,
      głowica aux `enemy_visible` / `enemy_in_crosshair`), rollout z GAE, update PPO z
      minibatchami po grach (całe sekwencje LSTM); wariant bez LSTM: `ppo.lstm=false`
- [x] Opcjonalna inicjalizacja enkodera, MLP cech i głowicy aux z DQN (`init_from_dqn`)
- [x] `scripts/train_ppo.py` (`--config`, `--set`), logi CSV + TensorBoard, ewaluacja
      okresowa na 8 grach równolegle, top-k + walidacja → `selected.pt`
- [x] Przestrzeń akcji `direct` (35 akcji): bez next/prev, z `SELECT_WEAPON2..7`
- [x] Normalizacja zwrotów (`ppo.norm_reward`); nagrodę z fazy 2 wpisać do
      `configs/phase3/ppo_lstm.toml`, gdy sweep wyłoni zwycięzcę
- [x] **Curriculum** (`src/curriculum.py`): np. `curriculum = "1/3/3,4,5"`,
      `promote_at = "20/15"` (średnie przypisane zabójstwa z ostatnich epizodów etapu)
- [x] **Population Based Training** (`src/pbt.py`, `scripts/pbt_phase3.sh`): 8 członków
      wymienia wagi przez wspólny katalog, strojone `ppo.lr`, `ppo.ent_coef`,
      `reward.alive`, `reward.death`
- [x] `scripts/evaluate.py --agent ppo` (`--deterministic` = argmax), `run_agent.py --agent ppo`
- [x] `scripts/compare_sweep.py` przyjmuje kilka sweepów naraz (PPO vs DQN w jednej tabeli)
- [ ] Uruchomić `sbatch scripts/sweep_phase3.sh` (5 wariantów × 3 seedy × 50 mln klatek):
      `lstm`, `ff`, `lstm_dqninit`, `lstm_curriculum`, `lstm_alive`
- [ ] Porównanie przy tym samym budżecie: DQN-max vs PPO-LSTM (3 seedy)
- [ ] Uruchomić PBT (`sbatch scripts/pbt_phase3.sh`) z najlepszym wariantem sweepa

**Wynik:** wybór przepisu do treningu finalnego.

## Faza 4: długi trening finalny

- [ ] Zwycięski przepis × 3 seedy × maksymalny budżet (200–500 mln klatek), mieszanka skilli
- [ ] Finalna polityka: najlepszy checkpoint (wybrany na walidacji), ewentualny ensemble seedów
      i reguła broni, jeśli nadal pomaga
- [ ] Ewaluacja 5 × 100 ep. na skill 1/3/5 kontra `cont3`, baseline skryptowy i człowiek
- [ ] Wykresy (`scripts/plot_results.py`): IQM ± CI, krzywe uczenia, Pareto zabójstwa vs
      przeżycie, histogram akcji
- [ ] Wideo najlepszego agenta (`scripts/run_agent.py --record`)

---

## Pliki

| Faza | Pliki |
|---|---|
| 1 | nowy `src/agents/policies.py`; `scripts/evaluate.py`, `src/evaluation.py` |
| 2 | `scripts/train.py`, `src/training.py`, `src/reward.py`, `src/agents/dqn/replay.py`, nowy `scripts/sweep.sbatch` |
| 3 | nowe `src/vec_env.py`, `src/agents/ppo/{network,agent,rollout}.py`, `scripts/train_ppo.py`; `src/actions.py`, `scenarios/deathmatch.cfg` |
| 4 | `scripts/plot_results.py`, `src/metrics.py` |

Do ponownego użycia: `src/env.py`, `src/preprocessing.py`, `src/game_state.py` (cechy + aux),
`src/reward.py` (`RewardShaper`), `src/metrics.py` (IQM, CI).

## Weryfikacja

- Po każdej zmianie `uv run ruff format . && uv run ruff check . && uv run pyright` oraz `uv run pytest`.
- Nowe testy: wrappery polityk, sum-tree PER, GAE i resetowanie stanu LSTM, vector env.
- Smoke test każdego przepisu lokalnie (`--total-frames 50000`) przed wysłaniem na klaster.
- Bramka po każdej fazie: wariant musi pobić poprzedni (skill 3 i 5, ≥3 seedy × 100 ep.).
