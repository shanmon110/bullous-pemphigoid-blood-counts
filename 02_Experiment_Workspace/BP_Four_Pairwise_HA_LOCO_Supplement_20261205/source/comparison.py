from prepare import *
import html

def main():
 summary=ROOT/'tables/HA_summary.csv'
 if not summary.exists():return
 ha=pd.read_csv(summary);old=pd.read_csv(PROJECT/'BP_Four_Pairwise_60Routes_20261202/tables/route_summary.csv');rows=[];interval_path=ROOT/'tables/HA_pooled_intervals.csv';ci=pd.read_csv(interval_path) if interval_path.exists() else pd.DataFrame()
 for pair,(s,c) in ROUTES.items():
  label=PAIRS[pair];h=ha[ha['pair']==label]
  if len(h)!=1:continue
  a=h.iloc[0];b=old[(old['pair']==label)&(old['selector']==s)&(old['classifier']==c)];assert len(b)==1;b=b.iloc[0]
  row=dict(pair=label,selector=s,classifier=c,patient_CV_n=int(b['n']),HA_LOCO_n=int(a['n']))
  for k in ['BP_recall','other_recall','balanced_accuracy','AUROC']:
   row['patient_CV_'+k]=float(b[k]);row['HA_LOCO_'+k]=float(a[k]);row['delta_'+k]=float(a[k]-b[k])
   if len(ci):
    z=ci[(ci['pair']==label)&(ci['metric']==k)]
    if len(z)==1:row['HA_LOCO_'+k+'_lower']=float(z.iloc[0]['lower']);row['HA_LOCO_'+k+'_upper']=float(z.iloc[0]['upper'])
  rows.append(row)
 if not rows:return
 pd.DataFrame(rows).to_csv(ROOT/'tables/HA_vs_patient_fivefold.csv',index=False,encoding='utf-8-sig')
 trs=[]
 for r in rows:
  for prefix,title in [('patient_CV_','M2：原患者分层五折'),('HA_LOCO_','M4：七轮HA留出汇总')]:
   cells=[r['pair'],r['selector']+'＋'+r['classifier'],title,str(r[prefix+'n']) if prefix+'n' in r else str(r['patient_CV_n'] if prefix=='patient_CV_' else r['HA_LOCO_n'])]+[f"{r[prefix+k]:.1%}" for k in ['BP_recall','other_recall','balanced_accuracy']]+[f"{r[prefix+'AUROC']:.3f}"]
   trs.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in cells)+'</tr>')
  cells=[r['pair'],'','变化（HA−五折）','']+[f"{100*r['delta_'+k]:+.1f}个百分点" for k in ['BP_recall','other_recall','balanced_accuracy']]+[f"{r['delta_AUROC']:+.3f}"]
  trs.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in cells)+'</tr>')
 text=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>M4 HA留出与M2五折结果对比</title><style>body{{font:16px system-ui;margin:35px;color:#243448}}td,th{{padding:12px;border-bottom:1px solid #ddd;text-align:left}}table{{border-collapse:collapse}}</style><h1>四组疾病对：M4 HA留出与M2原五折结果对比</h1><p>已汇总{len(rows)}/4组疾病对。只有七个HA均完成的疾病对才进入本表。</p><table><tr><th>疾病对</th><th>固定路线</th><th>验证方式</th><th>人数</th><th>BP召回率</th><th>另一病种召回率</th><th>两病平均召回率</th><th>AUC</th></tr>{''.join(trs)}</table><p>各HA的预测阈值仅由该轮训练部分内部验证确定。召回率从全部七个HA的患者级留出预测汇总，不是七个比例的简单平均。AUC由合并预测计算；各HA明细见tables/HA_by_cluster.csv。</p><p>原五折包含Unknown患者，HA留出排除Unknown；天疱疮组人群一致，其余三组人群构成不同，因此差值为描述性比较，不能全部归因于划分方法。BP患者可能出现在不同疾病对中，四组并非独立样本。固定路线曾据本队列结果选择，本次为同系统内探索性补充验证。</p><p>HA结果的患者bootstrap条件区间保存在tables/HA_pooled_intervals.csv；不对人群不同的两套结果作配对显著性检验。</p></html>'''
 (ROOT/'Comparison_Results.html').write_text(text)
if __name__=='__main__':main()
