"""Export CFPI comparison counts from preserved ManiSkill3 and RoboTwin episode logs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
MAIN = OUT.parent / 'main'
RT_SEEDS = dict(handover_block=5910000, place_shoe=5912000, stack_blocks_two=5911000, stamp_seal=5915000)
ORDER = list(RT_SEEDS)
BASELINES = [
    ('DP3（项目评测）', 'frozen_dp3', 'dp3_mv_dino_m1'),
    ('Future-Aux', 'aux_m1', 'aux_m1'),
    ('DynaGuide（项目适配）', 'dynaguide_m1', 'dynaguide_m1'),
    ('FWM（项目适配）', 'fwm_m1', 'fwm_m1'),
    ('CA3C-Adapt（项目适配）', 'ca3c_adapt', 'ca3c_adapt'),
    ('BCP-Adapt（项目适配）', 'bcp_adapt', 'bcp_adapt'),
    ('CD-JEPA v1', 'cd_jepa_adapt', 'cd_jepa_adapt'),
    ('TCD-Fix', 'tcd_fix_m1', None),
    ('TCD-JEPA / TCD-CI¹', 'tcd_adapt', 'tcd_ci_adapt'),
    ('TCD-Distill / TCD-CI-Distill¹', 'tcd_distill', 'tcd_ci_distill'),
    ('Aux-SameRes', 'aux_sameres_m1', 'aux_sameres_m1'),
    ('AAWR-Flow', 'aawr_flow', 'aawr_flow'),
    ('CFPI-Fix', 'cfpi_fix_m1', 'cfpi_fix_m1'),
    ('CFPI-NoProbe', 'cfpi_noprobe', 'cfpi_noprobe'),
    ('CFPI-Probe-Mask', 'cfpi_probe_mask', 'cfpi_probe_mask'),
    ('CFPI-JEPA', 'cfpi_adapt', 'cfpi_adapt'),
    ('CFPI-Distill', 'cfpi_distill', 'cfpi_distill'),
]
PUBLISHED = [
    ('Diffusion Policy（EnsembleVLA 交接权重）', 'dp', True),
    ('DP3（EnsembleVLA 交接权重）', 'dp3', True),
    ('X-VLA', 'xvla', False),
    ('π0.5（Motus 微调）', 'pi05', False),
    ('RoboActualizer', 'roboactualizer', False),
    ('FastWAM', 'fastwam', False),
    ('VR4WAM', 'vr4wam', False),
]


def src(dirname):
    return {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in sorted((MAIN / dirname).glob('*.json'))}


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line] if path.is_file() else []


def agg(blocks, method, partial=False, extended=False):
    result = [0, 0]
    for methods in blocks:
        if method not in methods:
            if not partial:
                return None
            continue
        row = methods[method]
        vec = row['end_ext_by_source' if extended else 'end_by_source']
        recorded_count = row['success_at_end_ext' if extended else 'success_at_end']
        assert sum(vec) == recorded_count
        result[0] += recorded_count
        result[1] += len(vec)
    return tuple(result) if result[1] else None


def pct(result):
    if not result:
        return '—'
    s, n = result
    return f'{100*s/n:.2f}% ({s}/{n})'


def markdown(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '| --- |' + ' ---: |' * (len(header)-1),
                      *['| ' + ' | '.join(row) + ' |' for row in rows]])


def write_csv(name, header, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        csv.writer(f).writerows([header, *rows])


def main():
    ms = src('maniskill3')
    rt = src('robotwin')
    mstd = [v for k,v in ms.items() if any(x in k for x in ('dev48_', 'indep48_', 'res48_'))]
    mood = [v for k,v in ms.items() if any(x in k for x in ('physood48_', 'confirm48_'))]
    mstd = [b['methods'] for v in mstd for b in v['conditions'].values()]
    mood = [b['methods'] for v in mood for b in v['conditions'].values()]
    mshared = [x for x in mstd if 'frozen_dp3' in x]
    mres = [c['methods'] for k, v in ms.items() if 'res48_' in k for c in v['conditions'].values()]
    res_dp = pct(agg(mres,'frozen_dp3'))
    res_cfpi = pct(agg(mres,'cfpi_adapt'))
    res_distill = pct(agg(mres,'cfpi_distill'))
    rstd = [v['methods'] for k,v in rt.items() if k.startswith(tuple(f'suite{s}' for s in 'ABCDEF'))]
    rdrop = [v['methods'] for k,v in rt.items() if k.startswith('suiteD')]
    rhandover = [rt['suiteD_handover_dev_f45']['methods']]
    rdef = [v['methods'] for k,v in rt.items() if k.startswith(('suiteE', 'suiteF'))]
    assert tuple(agg(g, 'cfpi_adapt')[1] for g in (mstd,mood,mshared,rstd,rdrop,rhandover,rdef)) == (1440,576,1152,400,71,19,163)
    assert (agg(mshared,'frozen_dp3'),agg(mshared,'cfpi_adapt'),agg(mshared,'cfpi_distill')) == ((255,1152),(898,1152),(894,1152))
    mh = ['方法', '标准 N=1440', 'DP3 共同归档子集 N=1152', '物理 OOD N=576']
    rh = ['方法', 'A–F 总体 N=400', 'E/F 物理 OOD N=163', 'Suite D 脱手 N=71', 'Suite D 早期交接 N=19']
    mr = [[label, *[pct(agg(g, m)) for g in (mstd, mshared, mood)]] for label,m,_ in BASELINES]
    rr = [[label, *[pct(agg(g, r)) for g in (rstd,rdef,rdrop,rhandover)]] for label,_,r in BASELINES]
    gh = ['方法', '交接 N=20', '摆鞋 N=20', '叠块 N=20', '盖章 N=20', '四任务 N=80']
    gr = []
    poses = {}
    stats = json.loads((OUT/'remote_suite_g/summary.json').read_text(encoding='utf-8'))
    for label,k,single in PUBLISHED:
        rows = [row for path in sorted((OUT/'remote_suite_g'/k).glob('results*.jsonl')) for row in read_lines(path)]
        successful = {}
        for row in rows:
            if row['status'] != 'complete':
                continue
            task, seed = row['task'], row['seed']
            assert RT_SEEDS[task] <= seed < RT_SEEDS[task]+20
            assert row['executed_ticks'] == row['extended_sim_ticks']
            key = task, seed
            pt = row['initial_object_xyz'] + row['initial_object_quaternion']
            ref = poses.setdefault(key, pt)
            assert max(abs(a-b) for a,b in zip(ref,pt,strict=True)) <= 1e-5
            successful[key] = row['success_at_end_ext']
        values = [[v for (t,_),v in successful.items() if t == task] for task in ORDER]
        counts = [(sum(v), len(v)) for v in values]
        cells = [pct((s,n)) if n==20 else ('无匹配权重' if single and i>0 else (f'进行中 {n}/20' if n else '待测'))
                 for i,(s,n) in enumerate(counts)]
        gr.append([label, *cells, pct((sum(successful.values()),80)) if len(successful)==80 else ('覆盖交接' if single else '待测')])
    lookup = {d['task']:d['methods'] for k,d in rt.items() if k.startswith('suiteG_')}
    checks = [('reserved48', 'res48', 'pick', 5913000), ('reserved48', 'res48', 'stack', 5914000),
              ('physood48', 'physood48', 'pick', 8800000), ('physood48', 'physood48', 'stack', 8800000),
              ('confirm48', 'confirm48', 'pick', 9900000), ('confirm48', 'confirm48', 'stack', 9900000)]
    ms_dp = read_lines(OUT/'remote_ms_dp'/'results.jsonl')
    dp_by_case = {}
    rdt_rows = read_lines(OUT/'remote_ms_rdt'/'results.jsonl')
    rdt_by_case = {}
    for row in rdt_rows:
        assert row['condition'] == 'normal' and row['source_scene'] == 'cfpi' and row['horizon'] == 50
        rdt_by_case.setdefault((row['suite'],row['task']),{})[row['seed']] = row['success_at_end']
    for row in ms_dp:
        assert row['condition'] == 'normal' and row['source_scene'] == 'cfpi' and row['horizon'] == 50
        dp_by_case.setdefault((row['suite'],row['task']),{})[row['seed']] = row['success_at_end']
    m_public_h = ['测试条件', '任务', 'Diffusion Policy（公开权重）', 'RDT-1B（公开权重）', 'CFPI-JEPA（原归档）', 'CFPI-Distill（原归档）']
    m_public_rows = []
    for alias, label, task, start in checks:
        rec = next(v for key,v in ms.items() if key.startswith(f'eval_{label}_{task}_') and key.endswith('exec2'))
        cb = [rec['conditions']['normal']['methods']]
        outcomes = dp_by_case.get((alias,task),{})
        seeds = set(range(start,start+48))
        assert set(outcomes).issubset(seeds)
        dp = pct((sum(outcomes.values()),48)) if set(outcomes)==seeds else (f'进行中 {len(outcomes)}/48' if outcomes else '待测')
        name = {'reserved48':'Reserved48','physood48':'PhysOOD48','confirm48':'Confirm48'}[alias]
        rdt_out = rdt_by_case.get((alias,task),{})
        assert set(rdt_out).issubset(seeds)
        rdt = pct((sum(rdt_out.values()),48)) if set(rdt_out)==seeds else (f'进行中 {len(rdt_out)}/48' if rdt_out else '待测')
        m_public_rows.append([name, {'pick':'抓方块','stack':'叠方块'}[task],dp,rdt,
                              pct(agg(cb,'cfpi_adapt')),pct(agg(cb,'cfpi_distill'))])
    assert len(ms_dp) <= 288
    mont = [sum(outcomes.values()) for outcomes in dp_by_case.values()]
    dp_count = sum(len(outcomes) for outcomes in dp_by_case.values())
    rdt_n = sum(map(len,rdt_by_case.values()))
    rdt_k = sum(sum(outs.values()) for outs in rdt_by_case.values())
    cb_all = [next(v for key,v in ms.items() if key.startswith(f'eval_{label}_{task}_') and key.endswith('exec2'))['conditions']['normal']['methods']
              for _,label,task,_ in checks]
    assert agg(cb_all,'cfpi_adapt') == (199,288) and agg(cb_all,'cfpi_distill') == (199,288)
    m_public_rows.append(['总体','两个任务',pct((sum(mont),288)) if dp_count==288 else f'已记 {dp_count}/288',
                          pct((rdt_k,288)) if rdt_n==288 else f'已记 {rdt_n}/288',
                          pct(agg(cb_all,'cfpi_adapt')),pct(agg(cb_all,'cfpi_distill'))])

    for label,k in [('BCP-Adapt（原归档）','bcp_adapt'),('CFPI-JEPA（原归档）','cfpi_adapt'),('CFPI-Distill（原归档）','cfpi_distill')]:
        cells = [pct(agg([lookup[t]],k,extended=True)) for t in ORDER]
        gr.append([label,*cells,pct(agg([lookup[t] for t in ORDER],k,extended=True))])
    for name,h,rows in [('maniskill3_comparison.csv',mh,mr),('robotwin_comparison.csv',rh,rr),('robotwin_suite_g_public_weights.csv',gh,gr)]:
        write_csv(name,h,rows)
    write_csv('maniskill3_public_weights.csv',m_public_h,m_public_rows)
    report = f'''# 两个基准的成功率对照表

主文建议各用一张表报告 ManiSkill3 和 RoboTwin 2.0 的统一协议结果。主表保留 DP3、Future-Aux、DynaGuide、FWM、BCP-Adapt、Aux-SameRes、AAWR-Flow、CFPI-JEPA 和 CFPI-Distill。其余适配和变体适合放完整附表。表内均为成功率及成功局数。破折号表示归档缺少该整列所需的记录。

## 表 1　ManiSkill3

{markdown(mh,mr)}

标准和物理 OOD 均包括从起点执行、恢复和强扰动恢复。DP3 共同归档子集只纳入带有 `frozen_dp3` 记录的任务、执行设置与条件块，统计所有方法在这些相同归档块下的成绩。项目的历史结果经过合并，开发集和独立集的归档种子元数据与当前入口存在差异，不能用当前 CLI 重建后直接和历史结果做逐种子配对。种子在原归档中有明确记录的 Reserved48（含三种条件，共 288 局）上，项目 DP3 为 {res_dp}，CFPI-JEPA 为 {res_cfpi}，CFPI-Distill 为 {res_distill}。若需复跑，优先使用 Reserved48、PhysOOD48 与代码定义的 Confirm48。

## 表 2　RoboTwin 2.0

{markdown(rh,rr)}

Suite D 是同一专家前缀下的脱手恢复，也是 A–F 总体的一部分。交接 N=19 进一步取自 Suite D。项目 DP3 是 Multi-View DINO 实现。表 1 和表 2 使用原时限步的成功判定。¹ TCD 的实现随平台变化，RoboTwin 使用带因果探测的 TCD-CI。

## 附表　ManiSkill3 公开权重从起点评测

{markdown(m_public_h,m_public_rows)}

固定为原任务、场景种子与物体物理设置，终点指标在第 50 步计算。Diffusion Policy 使用原生关节位置控制和上游的 8 步重规划设置。CFPI 使用末端位置增量控制，表中保留其原始运行结果。仅覆盖 `normal` 条件，两类中途恢复均未计入。

## 附表　RoboTwin Suite G 公开权重部署

{markdown(gh,gr)}

Suite G 由起点执行，无中途脱手。使用原套件规定的种子、质量与摩擦，并在延长时限判定成功。外部方法按上游原生控制器执行。按种子核对了外部方法间的初始物体位姿，CFPI 行从原归档单独得到，原始运行时与公开权重评测的动作执行接口有差异。公开权重的全零结果应连同时间预算和原生控制器说明一起呈现。DP / DP3 的发布权重只适用于交接，不能据此算四任务总分。X-VLA、π0.5、DP3 和 RoboActualizer 的首次完整快照时间为 `{stats['local_time']}`。

## 新增公开基线及所需数据

| 方法 | ManiSkill3 | RoboTwin 2.0 |
| --- | --- | --- |
| Diffusion Policy | RDT 作者发布的 `diffusion_policy/700.ckpt`，覆盖官方 PickCube 和 StackCube。原生关节位置控制。 | EnsembleVLA 发布了 `handover_block/base_dp`。 |
| 3D Diffusion Policy | 有项目训练的闭环结果。DP3 作者的公开权重未找到与这两个任务匹配的版本。 | 有项目 Multi-View DINO 的 Suite D 结果，以及 EnsembleVLA 发布的交接权重。 |
| RDT-1B | RDT 作者发布了包含两个任务的 `rdt/mp_rank_00_model_states.pt`，采用原生关节位置控制。 | 官方文档有 RoboTwin 部署说明。当前表使用已完整实测的 X-VLA 与 π0.5 代表语言策略。 |
| OpenVLA、Octo | RDT 作者发布了同一批 ManiSkill 任务的微调权重，可作为扩展对照。 | 没有纳入当前同协议结果。 |
| X-VLA、π0.5 | 当前下载的版本针对 RoboTwin 双臂任务。 | 公开 RoboTwin 微调权重，Suite G 实测。 |
| RoboActualizer、FastWAM、VR4WAM | 当前下载的版本针对 RoboTwin。 | 已核验权重，运行状态看附表和实验进度。 |

ManiSkill3 的恢复评测需要原项目的 `outputs/dp3_baseline_20261106/{{pick,stack}}/dp3_expert/best.pt` 来重建共享前缀。RoboTwin Suite D 需要 `robot_phase4/manifest.jsonl`、对应专家 HDF5 与 `plans_clean` / `plans_randomized` 种子文件。两项都不能从汇总成功率反推出逐局状态。发布版本、链接和执行状态见《对比实验进度》。
'''
    (OUT/'两数据集对比表.md').write_text(report,encoding='utf-8')

if __name__ == '__main__':
    main()




