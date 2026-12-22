import numpy as np, pandas as pd
from pathlib import Path

output = Path(__file__).resolve().parents[1] / "data" / "generated"
output.mkdir(exist_ok=True)
r=np.random.default_rng(221226)
n=10000
i=np.arange(n)
lot=i//25+1
w=i%25+1
c=(lot-1)%4
def noise(s):
    return r.normal(0,s,n)
def drift(s):
    return r.normal(0,s,400)[lot-1]
a=(c==1)*(np.clip((lot-80)/100,0,1))*(lot<225)
b=(c==3)*(np.clip((lot-210)/74,0,1))*(lot<349)
d=(c==0)*(lot>320)
tc=400+drift(.42)+noise(.22)
te=tc-.3-6.8*a+drift(.55)+noise(.25)
flow=200+drift(1.2)+noise(.7)
edge=50+drift(.65)+noise(.32)-8*b
p=2+drift(.016)+noise(.009)
t=60+noise(.1)
m=100+.42*(tc-400)+.11*(flow-200)+3*(p-2)+1.6*(t-60)+drift(.36)+noise(.26)+4.8*d
g=1+.99*(tc-te-.3)+.86*(50-edge)+drift(.48)+noise(.32)
xy=[(0,0,0)]
for radius,k in [(35,8),(70,8),(105,16),(140,16)]:
    xy.extend((radius,radius*np.cos(th),radius*np.sin(th)) for th in np.arange(k)*2*np.pi/k)
rad,x,y=np.array(xy).T
h=np.round(m[:,None]+g[:,None]*(.45-(rad/140)**2)+noise(.36)[:,None]*x/140+noise(.36)[:,None]*y/140+r.normal(0,.23,(n,49)),3)
avg=h.mean(1)
gap=h[:,0]-h[:,-16:].mean(1)
nu=100*np.ptp(h,axis=1)/(2*avg)
fail=(avg<97)|(avg>103)|(nu>3)
ids=np.char.mod('W%05d',i+1)
df=pd.DataFrame(dict(wafer_id=ids,lot_id=np.char.mod('L%03d',lot),slot=w,start_time=pd.date_range('2026-01-01',periods=n,freq='3min'),chamber=np.array(list('ABCD'))[c],temp_center_C=tc,temp_edge_C=te,total_flow_sccm=flow,edge_flow_pct=edge,pressure_Torr=p,time_s=t,mean_nm=avg,center_nm=h[:,0],edge_mean_nm=h[:,-16:].mean(1),gap_nm=gap,NU_pct=nu,result=np.where(fail,'FAIL','PASS')))
cols = df.select_dtypes(include="float").columns
df[cols] = df[cols].round(6)
pts=pd.DataFrame(dict(wafer_id=np.repeat(ids,49),point_id=np.tile(np.arange(1,50),n),radius_mm=np.tile(rad,n).astype(int),x_mm=np.tile(x.round(3),n),y_mm=np.tile(y.round(3),n),thickness_nm=h.ravel()))
print(pd.crosstab(df.chamber,df.result),fail.sum(),(nu>3).sum(),flush=True)
assert pts.wafer_id.nunique()==n and df.wafer_id.is_unique and len(pts)==490000
for name,data in [('wafers',df),('points',pts)]:
    data.to_csv(output / (name+'.csv'),index=False,encoding='utf-8-sig')
