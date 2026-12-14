from pathlib import Path
import json,time,html,os
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
PAIRS={'Pemphigus':'天疱疮','Eczema':'湿疹','Urticaria':'荨麻疹','Prurigo':'痒疹'}
SELECTORS=['Full','L1','mRMR','RFECV','TreeSHAP','L1GRFECV'];CLFS=['LR','RF','SVM','KNN','GNB','XGBoost','LightGBM','CatBoost','AdaBoost','DART']
def read(p):return json.loads(p.read_text())
def render():
 s=read(ROOT/'qa/status.json');rs=[read(p) for p in (ROOT/'qa/results').glob('*.json')];outer=[r for r in rs if r['task']!='FinalTraining'];final=len(rs)-len(outer)
 stamp=datetime.fromtimestamp(s['updated'],ZoneInfo('Asia/Shanghai')).strftime('%m月%d日 %H:%M:%S');stale=time.time()-s['updated']>60
 state='进度暂未更新' if stale else {'running':'正在运行','complete':'全部完成','failed':'运行异常'}.get(s['state'],s['state'])
 body=f'<header><div><span class="eyebrow">BP · 四组独立鉴别实验</span><h1>模型比较进度</h1><p>6种特征策略 × 10种分类器，分别比较四个疾病对。</p></div><div class="badge">● {state}<small>更新于 {stamp} · 北京时间</small></div></header>'
 completed_routes=sum(sum(r['pair']==p and r['selector']==f and r['classifier']==c for r in outer)==5 for p in PAIRS for f in SELECTORS for c in CLFS)
 body+='<section class="stats">'+''.join(f'<article><span>{a}</span><strong>{b}<small> / {c}</small></strong><p>{d}</p></article>' for a,b,c,d in [('完整比较路线',completed_routes,240,'一条路线完成五折后才计入'),('已完成测试折',len(outer),1200,'每个疾病对60条路线 × 五折'),('全数据最终训练',final,240,'五折比较后执行，用于保存模型')])+'</section>'
 body+='<h2>现在跑到哪里了</h2><section class="running">'
 progress={x['name']:x for x in s['progress']}
 for name in s['active']:
  parts=name.split('__');pair=parts[0].replace('BP_vs_','');fold=parts[1].replace('CV5_ALL_','第')+'折' if 'CV5' in parts[1] else '全数据训练';p=progress.get(name,{});n=p.get('valid',0)
  body+=f'<article><span class="eyebrow">BP ＋ {PAIRS.get(pair,pair)} · {fold}</span><h3>{parts[2]} <span class="muted">＋</span> {parts[3]}</h3><p>有效调参配置 <b>{n} / 30</b></p><div class="bar"><i style="width:{n/30*100:.2f}%"></i></div><small>每个配置在训练内部做三折验证</small></article>'
 if not s['active']:body+='<article>当前没有正在执行的任务。</article>'
 body+='</section><h2>四组完成情况</h2><section class="pairs">'
 for pair,label in PAIRS.items():
  rr=[r for r in outer if r['pair']==pair];n=len(rr);routes=sum(sum(r['selector']==f and r['classifier']==c for r in rr)==5 for f in SELECTORS for c in CLFS)
  body+=f'<article><h3>BP ＋ {label}</h3><strong>{routes}<small> / 60 条完整路线</small></strong><div class="bar"><i style="width:{n/300*100:.2f}%"></i></div><p>{n} / 300 个测试折完成</p></article>'
 body+='</section><h2>路线明细</h2><p class="muted">每个格子表示五个测试折已完成多少。5/5才是一条完整路线。</p><nav>'
 for i,(p,label) in enumerate(PAIRS.items()):body+=f'<button class="{"on" if i==0 else ""}" onclick="show(\'{p}\',this)">BP ＋ {label}</button>'
 body+='</nav>'
 for i,(pair,label) in enumerate(PAIRS.items()):
  body+=f'<div class="route scroll" id="{pair}" style="display:{"block" if i==0 else "none"}"><table><thead><tr><th>特征策略</th>'+''.join(f'<th>{c}</th>' for c in CLFS)+'</tr></thead><tbody>'
  for f in SELECTORS:
   body+=f'<tr><th>{f}</th>'
   for c in CLFS:
    n=sum(r['pair']==pair and r['selector']==f and r['classifier']==c for r in outer);active=any(f'BP_vs_{pair}__' in a and a.endswith(f'__{f}__{c}') for a in s['active']);cl='done' if n==5 else ('live' if active else '')
    body+=f'<td class="{cl}">{n}/5'+(' · 运行' if active else '')+'</td>'
   body+='</tr>'
  body+='</tbody></table></div>'
 body+='<h2>已完成单折成绩</h2><p class="muted">这里是单个测试折的初步结果，不能代表完整五折成绩。阈值从对应训练内部验证预测中选择。</p>'
 if outer:
  body+='<div class="scroll"><table><thead><tr><th>疾病对</th><th>路线</th><th>测试折</th><th>BP召回率</th><th>另一病种召回率</th><th>两病平均召回率</th><th>AUC</th></tr></thead><tbody>'
  for r in outer[-20:]:
   m=r['test'];body+=f'<tr><th>BP＋{PAIRS[r["pair"]]}</th><td>{r["selector"]}＋{r["classifier"]}</td><td>{r["task"].replace("CV5_ALL_","")}</td>'+''.join(f'<td>{m[k]:.1%}</td>' for k in ['BP_recall','other_recall','balanced_accuracy'])+f'<td>{m["AUROC"]:.3f}</td></tr>'
  body+='</tbody></table></div>'
 else:body+='<div class="empty">还没有完成的测试折。正在进行首批模型的内部调参，完成后这里自动显示成绩。</div>'
 body+='<footer><b>本轮设置</b>　四组分别训练 · 七个HA全部BP · 原患者五折 · 内部三折 · 去掉显式缺失标记 · 验证选择阈值 · 不重采样 · 不做HA测试<p>页面每10秒刷新；若更新时间超过60秒，会提示进度暂未更新。路线测试成绩用于比较，最终路线按内部验证选定。</p><a href="tables/route_summary.csv">完整五折结果CSV</a>　<a href="tables/completed_folds.csv">单折结果CSV</a>　<a href="Protocol.md">完整实验方案</a></footer>'
 css='''*{box-sizing:border-box}body{margin:0;background:#f5f7fa;color:#172f43;font:15px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}main{max-width:1350px;margin:auto;padding:42px 30px}header{display:flex;justify-content:space-between;gap:24px;align-items:center;margin-bottom:28px}h1{font-size:36px;letter-spacing:-1px;margin:5px 0}h2{font-size:21px;margin:35px 0 14px}h3{font-size:18px;margin:5px 0 12px}p{margin:8px 0;color:#5c6e7c}.eyebrow{font-size:12px;color:#517286;letter-spacing:1px}.badge{color:#12765e;background:#e4f4ed;padding:12px 18px;border-radius:12px;white-space:nowrap}.badge small{display:block;color:#527769;font-size:12px}section{display:grid;gap:16px}.stats{grid-template-columns:repeat(3,1fr)}article{background:white;border:1px solid #e0e7ec;border-radius:14px;padding:22px}.stats strong{display:block;font-size:36px;margin:5px 0}strong small{font-size:14px;font-weight:400;color:#758694}.stats p,article>small{font-size:12px;color:#758694}.running{grid-template-columns:repeat(2,1fr)}.running article{border-top:3px solid #3788a2}.bar{height:7px;background:#e9eef2;border-radius:10px;overflow:hidden;margin:14px 0}.bar i{display:block;height:100%;background:#348b9e;border-radius:10px}.pairs{grid-template-columns:repeat(4,1fr)}.pairs strong{font-size:26px}.muted{color:#758694}nav{display:flex;gap:8px;margin:18px 0}button{background:white;border:1px solid #d6e0e7;padding:10px 18px;border-radius:8px;color:#597082;cursor:pointer;font:inherit}button.on{background:#193f56;color:white;border-color:#193f56}.scroll{overflow:auto;background:white;border:1px solid #e0e7ec;border-radius:12px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px}th,td{padding:13px 15px;border-bottom:1px solid #edf1f4;text-align:left}thead{background:#edf2f6}td{color:#667f90}.live{background:#e6f3f7;color:#136380;font-weight:600}.done{background:#e4f4ed;color:#17715d}.empty{padding:30px;background:white;border-radius:12px;color:#758694}footer{border-top:1px solid #dce4ea;margin-top:35px;padding-top:24px;font-size:12px;color:#607888}a{color:#236d91}@media(max-width:850px){header{display:block}.badge{display:inline-block;margin-top:15px}.pairs,.stats{grid-template-columns:repeat(2,1fr)}.running{grid-template-columns:1fr}main{padding:24px 16px}nav{flex-wrap:wrap}}'''
 script="function show(id,b){document.querySelectorAll('.route').forEach(x=>x.style.display=x.id===id?'block':'none');document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('on',x===b))}"
 page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="10"><title>BP四组实验 · 实时进度</title><style>'+css+'</style><main>'+body+'</main><script>'+script+'</script></html>'
 tmp=ROOT/'Dashboard.tmp';tmp.write_text(page,encoding='utf-8');tmp.replace(ROOT/'Dashboard.html')
if __name__=='__main__':
 while True:
  try:render()
  except Exception as e:print(repr(e),flush=True)
  time.sleep(10)
