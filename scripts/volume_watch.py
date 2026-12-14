"""Volume-first A-share review. Pattern observations only, never trade instructions."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import statistics
import sys
from zoneinfo import ZoneInfo

MAIN = ('000','001','002','003','600','601','603','605')
PREFIX = {'sh':('600','601','603','605','688','689'), 'sz':('000','001','002','003','300','301','302'), 'bj':('920',)}

def rank(frame):
    a = frame[[r.market in PREFIX and r.code.startswith(PREFIX[r.market]) for r in frame.itertuples()]]
    a = a[(a.volume>0)&(a.amount>0)&(a.close>0)&(a.prev_close>0)].sort_values(['volume','code'],ascending=[False,True])
    if not a.code.is_unique or set(a.market)!=set(PREFIX) or len(a)<4500 or a.iloc[299].volume==a.iloc[300].volume:
        raise ValueError('Incomplete market, duplicate code or rank 300 tie')
    return a.head(300).copy()

def hit(r):
    limit=(Decimal(str(r.prev_close))*Decimal('1.10')).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)
    return Decimal(str(r.close))==limit and r.close==r.high

def pattern(rows):
    flags=[hit(r) for r in rows]
    strikes=[i for i,b in enumerate(flags) if b]
    if not strikes:return None
    j=strikes[-1]
    start=j
    while start and flags[start-1]: start-=1
    wave=rows[j:]
    peak=max(r.high for r in wave)
    last=rows[-1]
    dd=100*(1-last.close/peak)
    base=rows[start].low
    status='观察'
    if j==len(rows)-1:status='新封板或连板'
    elif any(r.low<base for r in rows[j+1:]):status='跌破启动低点'
    elif start==0:status='窗口边界待核'
    elif rows[start].low==rows[start].high:status='一字启动待核'
    elif 2<=len(wave)-1<=8 and 4<=dd<=12 and statistics.mean(r.volume for r in rows[j+1:])<=0.8*statistics.mean(r.volume for r in rows[start:j+1]):
        status='缩量回调待核'
    return dict(last_limit=rows[j].date,first_in_run=rows[start].date,days_since=len(wave)-1,
                limit_count=len(strikes),streak=j-start+1,drawdown_pct=round(dd,2),base=base,
                phase=status,catalyst='未核实',limit_evidence='10%价格推算，需核对涨停池')

def review(top,frames,old,out):
    report=[]; eligible=0
    tables=[{r.code:r for r in f.itertuples()} for f in frames]
    for no,r in enumerate(top.itertuples(),1):
        if not r.code.startswith(MAIN) or r.code not in old:continue
        rows=[t.get(r.code) for t in tables]
        if len(rows)!=20 or any(x is None or x.volume<=0 or x.amount<=0 or x.prev_close<=0 or 'ST' in x.name.upper() or '退' in x.name for x in rows):continue
        eligible+=1
        signal=pattern(rows)
        if signal:
            if any(abs(x.close-y.prev_close)>=.005 for x,y in zip(rows,rows[1:])):
                signal['phase']='复权待核'
            report.append(dict(rank=no,code=r.code,name=r.name,volume_shares=int(r.volume),**signal))
    out.mkdir(exist_ok=True,parents=True)
    top=top.rename(columns={'volume':'volume_shares'})
    top.insert(0,'rank',range(1,301))
    top.to_csv(out/'volume_top300.csv',index=False,encoding='utf-8-sig')
    payload=dict(date=str(top.iloc[0].date),sort='volume_shares',count=300,eligible=eligible,observations=report,
                 status='仅形态初筛，需复核涨停、行业、公告和风险，不构成买入信号')
    (out/'volume_review.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    print(payload['date'],eligible,len(report))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--run-dir',type=Path,required=True)
    args=cli.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.agents/skills/data-access/scripts'))
    from sources import astock_ported as src
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    now=datetime.now(ZoneInfo('Asia/Shanghai'))
    day=now.date().isoformat()
    dates=[]
    for offset in range(10):
        t=pd.Timestamp(day)-pd.DateOffset(months=offset)
        dates=sorted([str(r.date) for r in src.trading_calendar(t.year,t.month).itertuples() if r.is_open and str(r.date)<=day]+dates)
        if offset==0 and day not in dates:return
        if len(dates)>=120:break
    if len(dates)<120 or now.hour<17:raise ValueError('Insufficient calendar or close not published')
    cache=Path('.local/volume-days');cache.mkdir(parents=True,exist_ok=True)
    def fetch(d):
        file=cache/(d+'.csv')
        if file.exists(): a=pd.read_csv(file,dtype={'code':str})
        else:
            a=src.tdx_daily_package(d.replace('-',''))
            a=a[[r.market in PREFIX and r.code.startswith(PREFIX[r.market]) for r in a.itertuples()]]
        if set(a.date)!={d} or not a.code.is_unique or len(a)<4500 or set(a.market)!=set(PREFIX):
            raise ValueError('Invalid daily package '+d)
        if not file.exists():a.to_csv(file,index=False)
        return a
    current=fetch(day)
    top=rank(current)
    codes=set(top.code)
    def subset(d):
        f=fetch(d)
        return f[f.code.isin(codes)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        prior=list(pool.map(subset,[dates[-120],*dates[-20:-1]]))
    review(top,prior[1:]+[current[current.code.isin(codes)]],set(prior[0].code),args.run_dir)

if __name__=='__main__':main()
