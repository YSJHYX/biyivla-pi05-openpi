# 闭合量标定证据（`--closure-evidence`）

`--g7-dagger` 要求一份 `g7-closure-evidence-v1` 记录，证明手套的闭合量对这只手是标定过的
（`scripts/biyi_real/g7_dagger.py` 的 `load_closure_evidence`，运行时逐份重新核对）。这个目录放随仓库
带来的记录：每个子目录一份记录和它引用的回放报告，记录以相对路径引用同目录下的报告，拉取后直接可用。
录制本身不进仓库。

## right_g7v2_pinch_2026-12-15/

用户自己的右手 G7 手套（G7V2）2026-12-15 的一次真实捏合录制。

| 项 | 值 |
| --- | --- |
| 闭合来源 | `aperture`（拇指尖–食指尖距离） |
| 端点 | 张开 `--aperture-neutral-mm 108.57`，捏紧 `--aperture-active-mm 8.51` |
| take | `pinch-1` |
| 录制 | 厂商工具 `g7_replay` 的 `replay.csv`（SDK 1.2.8.7；4526 帧，1131 个控制 tick = 37.7 s） |
| 回放 | `g7_mode5_replay_check.py`，AVP 自带的校准文件（neutral 14.97°，active 66.26°） |
| 距离 min / p05 / p95 / max | 6.9 / 7.77 / 115.82 / 121.26 mm |
| 检查 | `reaches_the_open_end`、`reaches_the_closed_end` 都通过 |

这份录制只能生成 `aperture` 的记录：它回放出的食指弯曲闭合量最高到 0.70，到不了闭合端，
`index_flexion` 的检查不通过。记录只对上面这两个端点有效；换成别的端点或别的闭合来源都会被拒绝。

用法（真机客户端和控制台相同，在仓库根目录；其余参数见 `scripts/biyi_real/README.md` 和
`scripts/biyi_web/G7_OFFLINE.md`）：

```bash
  --closure-source aperture \
  --aperture-neutral-mm 108.57 --aperture-active-mm 8.51 \
  --closure-evidence scripts/biyi_real/closure_evidence/right_g7v2_pinch_2026-12-15/closure-evidence.json
```

## 给另一只手套生成一份

两个工具都在 `scripts/biyi_real/`，不连硬件。用能导入 `sg100_teleop`、numpy、scipy、matplotlib 的
Python 环境（AVP-SG100 的那个）；AVP 树不在运行器默认位置时用 `G7_AVP_ROOT` 指明。

```bash
python -I -B scripts/biyi_real/g7_mode5_replay_check.py <录制目录> --out <新目录>
python -I -B scripts/biyi_real/make_closure_evidence.py --out <新目录>/closure-evidence.json \
  --closure-source aperture --neutral-mm <张开距离> --active-mm <捏紧距离> \
  --take pinch-1=<新目录>/mode5_report.json
```

第一个命令回放录制目录里的 `replay.csv`，写出 `mode5_report.json`；第二个命令用运行器自己的检查
重新读这份报告，全部通过才写记录（合成自检报告、没走完行程的录制都不写）。报告放在记录所在的
目录里时，记录引用它用的就是相对路径。把记录和报告一起提交，录制不提交。默认来源
`index_flexion` 的记录还会写下所用校准文件的路径（当时的绝对路径）和哈希，运行时核对的是哈希。
