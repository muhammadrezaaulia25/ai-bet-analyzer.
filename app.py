import os,re,json,base64,math,sqlite3
from io import BytesIO
from datetime import datetime,timezone
import requests,pandas as pd,streamlit as st
from PIL import Image
DB=os.path.join(os.path.dirname(__file__),"history.sqlite3")
URL="https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL="openai/gpt-4o-mini"
st.set_page_config(page_title="AI Bet Analyzer",page_icon="⚽",layout="wide")
def connect():
 c=sqlite3.connect(DB,check_same_thread=False)
 c.execute("CREATE TABLE IF NOT EXISTS analyses(id INTEGER PRIMARY KEY,created_at TEXT,home TEXT,away TEXT,league TEXT,hxg REAL,axg REAL,result TEXT,note TEXT)")
 c.commit();return c
def save(home,away,league,hxg,axg,result,note):
 c=connect();c.execute("INSERT INTO analyses(created_at,home,away,league,hxg,axg,result,note) VALUES(?,?,?,?,?,?,?,?)",(datetime.now(timezone.utc).isoformat(),home,away,league,hxg,axg,json.dumps(result),note));c.commit();c.close()
def pmf(k,l):return math.exp(-l)*l**k/math.factorial(k)
def matrix(hxg,axg,rho=0.,N=12):
 p=[[pmf(h,hxg)*pmf(a,axg) for a in range(N+1)] for h in range(N+1)]
 if rho:
  for (h,a),tau in {(0,0):1-hxg*axg*rho,(0,1):1+hxg*rho,(1,0):1+axg*rho,(1,1):1-rho}.items():p[h][a]*=max(0,tau)
 s=sum(map(sum,p));return [[v/s for v in row] for row in p]
def calc(m):
 H=D=A=B=0.;totals={};scores=[]
 for h,row in enumerate(m):
  for a,p in enumerate(row):
   if h>a:H+=p
   elif h==a:D+=p
   else:A+=p
   if h and a:B+=p
   totals[h+a]=totals.get(h+a,0)+p;scores.append((p,h,a))
 out={"Home win":H,"Draw":D,"Away win":A,"BTTS Yes":B,"BTTS No":1-B}
 for x in [.5,1.5,2.5,3.5,4.5]:
  o=sum(p for g,p in totals.items() if g>x);out[f"Over {x}"]=o;out[f"Under {x}"]=1-o
 scores.sort(reverse=True);return out,[(h,a,p) for p,h,a in scores[:5]]
def handicap(m,line):
 def one(l):
  w=p=lo=0.
  for h,row in enumerate(m):
   for a,v in enumerate(row):
    x=h-a+l
    if x>1e-9:w+=v
    elif x< -1e-9:lo+=v
    else:p+=v
  return w,p,lo
 if abs(line*4-round(line*4))>1e-8:raise ValueError("Handicap harus kelipatan 0.25")
 if round(line*4)%2==0:return one(line)
 low=math.floor(line*2)/2;u=one(low);v=one(low+.5)
 return tuple((u[i]+v[i])/2 for i in range(3))
def xg_from_averages(hgf,hga,agf,aga,adv=1.08):
 return min(4.5,max(.05,(hgf+aga)/2*adv)),min(4.5,max(.05,(agf+hga)/2/adv))
def ask_or(key,model,messages,tokens=1300):
 r=requests.post(URL,headers={"Authorization":"Bearer "+key,"Content-Type":"application/json","HTTP-Referer":"http://localhost:8501","X-Title":"AI Bet Analyzer"},json={"model":model,"temperature":.1,"max_tokens":tokens,"messages":messages},timeout=100)
 if r.status_code>=400:raise RuntimeError(f"OpenRouter {r.status_code}: {r.text[:500]}")
 return r.json()["choices"][0]["message"]["content"]
def json_reply(s):return json.loads(re.sub(r"^```(?:json)?\s*|\s*```$","",s.strip(),flags=re.I))
def screenshot_read(key,model,data):
 b=base64.b64encode(data).decode()
 prompt="""Extract visible football match and betting markets. Return JSON only:
{"home_team":null,"away_team":null,"competition":null,"kickoff":null,"markets":[{"market":"1X2|TOTALS|ASIAN_HANDICAP|BTTS|OTHER","selection":"visible text","line":null,"decimal_odds":null}],"uncertain_fields":[],"notes":""}
Never guess unreadable teams, odds or lines; use null. Include only visible markets."""
 s=ask_or(key,model,[{"role":"system","content":"Careful screenshot OCR. Never invent values."},{"role":"user","content":[{"type":"text","text":prompt},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+b}}]}],1000)
 return json_reply(s)
def ai_explain(key,model,match,xg,probs,scores,ah,odds):
 data={"match":match,"expected_goals":xg,"probabilities":probs,"top_scorelines":scores,"asian_handicap":ah,"odds_comparison":odds}
 return ask_or(key,model,[{"role":"system","content":"Jelaskan analisis statistik sepak bola dalam Bahasa Indonesia. Jangan menjanjikan hasil, mengarang data, atau mengubah angka. Tegaskan bahwa model sederhana belum terkalibrasi dan data input harus diverifikasi. Jelaskan keterbatasan dan kapan tidak cukup data untuk kesimpulan."},{"role":"user","content":json.dumps(data,ensure_ascii=False)}],1400)
st.title("⚽ AI Bet Analyzer")
st.caption("Screenshot OCR · Poisson/Dixon-Coles · Asian Handicap · History · Backtesting")
st.warning("Alat riset probabilitas, bukan jaminan hasil atau instruksi memasang taruhan. Verifikasi semua input dan jangan gunakan uang kebutuhan/pinjaman.")
with st.sidebar:
 st.header("OpenRouter")
 key=st.text_input("API Key",type="password",value=os.getenv("OPENROUTER_API_KEY",""))
 modelname=st.text_input("Model",value=os.getenv("OPENROUTER_MODEL",DEFAULT_MODEL))
 st.caption("Untuk OCR pilih model vision yang tersedia. API mungkin berbayar; cek harga dahulu.")
 rho=st.slider("Dixon-Coles rho (eksperimental)",-0.15,0.15,0.,.01)
tabs=st.tabs(["📷 Screenshot","📊 Match Analysis","🗂️ History","🧪 Backtesting","📘 Panduan"])
with tabs[0]:
 st.subheader("Upload screenshot odds")
 up=st.file_uploader("PNG / JPG",["png","jpg","jpeg"])
 if up:
  raw=up.getvalue();st.image(raw,use_container_width=True)
  if st.button("Baca screenshot dengan AI",type="primary"):
   if not key:st.error("Masukkan API key di sidebar.")
   else:
    try:
     im=Image.open(BytesIO(raw)).convert("RGB");b=BytesIO();im.save(b,format="JPEG",quality=90)
     with st.spinner("Membaca gambar..."):st.session_state.ocr=screenshot_read(key,modelname,b.getvalue())
    except Exception as e:st.error(str(e))
 if "ocr" in st.session_state:
  st.json(st.session_state.ocr)
  if st.button("Gunakan nama tim pada formulir"):
   st.session_state.pref_home=st.session_state.ocr.get("home_team") or "";st.session_state.pref_away=st.session_state.ocr.get("away_team") or ""
  st.download_button("Unduh hasil OCR JSON",json.dumps(st.session_state.ocr,ensure_ascii=False,indent=2),"ocr_result.json","application/json")
with tabs[1]:
 st.subheader("Masukkan statistik pertandingan")
 c1,c2=st.columns(2)
 with c1:
  home=st.text_input("Tim kandang",st.session_state.get("pref_home",""),key="home")
  hgf=st.number_input("Rata-rata gol cetak home",0.,5.,1.55,.05);hga=st.number_input("Rata-rata kebobolan home",0.,5.,1.05,.05)
 with c2:
  away=st.text_input("Tim tandang",st.session_state.get("pref_away",""),key="away")
  agf=st.number_input("Rata-rata gol cetak away",0.,5.,1.15,.05);aga=st.number_input("Rata-rata kebobolan away",0.,5.,1.45,.05)
 league=st.text_input("Liga / kompetisi");sample=st.number_input("Jumlah pertandingan dalam sampel",1,50,10);note=st.text_input("Sumber data / catatan")
 manual=st.checkbox("Isi expected goals manual")
 if manual:
  a,b=st.columns(2)
  with a:hxg=st.number_input("Home expected goals",.05,5.,1.35,.05)
  with b:axg=st.number_input("Away expected goals",.05,5.,1.05,.05)
 else:
  hxg,axg=xg_from_averages(hgf,hga,agf,aga);st.write(f"Estimasi formula sederhana: **{hxg:.2f} – {axg:.2f}**")
 st.caption("Formula gol cetak/kebobolan adalah estimasi kasar, bukan xG provider atau model terlatih.")
 st.markdown("#### Odds decimal (opsional)")
 odds={}
 for name in ["Home win","Draw","Away win","Over 2.5","Under 2.5","BTTS Yes","BTTS No"]:
  odds[name]=st.number_input("Odds "+name,1.01,100.,2.,.01,key="od_"+name)
 line=st.selectbox("Asian handicap sisi tim kandang",[-1.5,-1.25,-1.,-.75,-.5,-.25,0.,.25,.5,.75,1.,1.25,1.5],index=5)
 if st.button("Hitung semua probabilitas",type="primary"):
  if not home.strip() or not away.strip():st.error("Isi nama kedua tim.")
  else:
   m=matrix(hxg,axg,rho);probs,scores=calc(m);ah=handicap(m,line)
   comp={k:{"model_probability":probs[k],"odds":v,"break_even":1/v,"edge_pp":(probs[k]-1/v)*100} for k,v in odds.items()}
   result={"probabilities":probs,"top_scores":[{"score":f"{h}-{a}","probability":p} for h,a,p in scores],"asian_handicap":{"line":line,"win":ah[0],"push":ah[1],"lose":ah[2]},"odds_comparison":comp}
   st.session_state.result=result;st.session_state.match={"home":home,"away":away,"league":league,"sample":sample,"note":note};st.session_state.xg=(hxg,axg);save(home,away,league,hxg,axg,result,note)
 if "result" in st.session_state:
  r=st.session_state.result;match=st.session_state.match;hxg,axg=st.session_state.xg
  st.divider();st.markdown(f"### {match['home']} vs {match['away']}");st.caption(f"{match['league']} · sampel {match['sample']} laga · {match['note']}")
  a,b,c=st.columns(3);a.metric("Home win",f"{r['probabilities']['Home win']*100:.1f}%");b.metric("Draw",f"{r['probabilities']['Draw']*100:.1f}%");c.metric("Away win",f"{r['probabilities']['Away win']*100:.1f}%")
  st.markdown("#### Over / Under");st.dataframe(pd.DataFrame([{"Total":v,"Over %":round(r['probabilities'][f'Over {v}']*100,2),"Under %":round(r['probabilities'][f'Under {v}']*100,2)} for v in [.5,1.5,2.5,3.5,4.5]]),hide_index=True,use_container_width=True)
  a,b=st.columns(2);a.metric("BTTS Yes",f"{r['probabilities']['BTTS Yes']*100:.1f}%");b.metric("BTTS No",f"{r['probabilities']['BTTS No']*100:.1f}%")
  ah=r["asian_handicap"];st.markdown(f"#### Asian Handicap home {ah['line']:+.2f}")
  a,b,c=st.columns(3);a.metric("Win",f"{ah['win']*100:.1f}%");b.metric("Push / split",f"{ah['push']*100:.1f}%");c.metric("Lose",f"{ah['lose']*100:.1f}%")
  st.markdown("#### Top 5 scorelines");st.dataframe(pd.DataFrame(r["top_scores"]),hide_index=True)
  st.markdown("#### Odds vs probabilitas")
  rows=[{"Market":k,"Model %":round(v["model_probability"]*100,2),"Break-even %":round(v["break_even"]*100,2),"Edge pp":round(v["edge_pp"],2),"Odds":v["odds"]} for k,v in r["odds_comparison"].items()]
  st.dataframe(pd.DataFrame(rows),hide_index=True);st.caption("Break-even 1/odds belum mengoreksi margin bookmaker. Edge bukan jaminan value.")
  if st.button("Minta AI menjelaskan hasil"):
   if not key:st.error("Masukkan API key.")
   else:
    try:
     with st.spinner("AI menyusun penjelasan..."):st.session_state.explanation=ai_explain(key,modelname,match,{"home":hxg,"away":axg},r["probabilities"],r["top_scores"],ah,r["odds_comparison"])
    except Exception as e:st.error(str(e))
  if "explanation" in st.session_state:st.markdown("#### Penjelasan AI");st.write(st.session_state.explanation)
  st.download_button("Export analisis JSON",json.dumps({"match":match,"xg":{"home":hxg,"away":axg},"result":r},ensure_ascii=False,indent=2),"analysis.json","application/json")
with tabs[2]:
 st.subheader("Riwayat lokal")
 conn=connect();hist=pd.read_sql_query("SELECT id,created_at,home,away,league,hxg,axg,note FROM analyses ORDER BY id DESC LIMIT 500",conn);conn.close()
 if hist.empty:st.info("Belum ada riwayat.")
 else:
  st.dataframe(hist,hide_index=True,use_container_width=True);st.download_button("Export riwayat CSV",hist.to_csv(index=False),"analysis_history.csv","text/csv")
  if st.button("Hapus seluruh riwayat"):
   conn=connect();conn.execute("DELETE FROM analyses");conn.commit();conn.close();st.rerun()
with tabs[3]:
 st.subheader("Backtesting CSV")
 st.markdown("Kolom wajib: `home_xg, away_xg, actual_home_goals, actual_away_goals`. Gunakan data historis kronologis dan pisahkan data latih/uji.")
 template=pd.DataFrame([{"home_team":"Team A","away_team":"Team B","home_xg":1.4,"away_xg":.9,"actual_home_goals":2,"actual_away_goals":0},{"home_team":"Team C","away_team":"Team D","home_xg":1.1,"away_xg":1.2,"actual_home_goals":1,"actual_away_goals":1}])
 st.download_button("Unduh template CSV",template.to_csv(index=False),"backtest_template.csv","text/csv")
 f=st.file_uploader("Upload CSV hasil aktual",["csv"],key="bt")
 if f:
  try:
   df=pd.read_csv(f);req=["home_xg","away_xg","actual_home_goals","actual_away_goals"];miss=[x for x in req if x not in df.columns]
   if miss:st.error("Kolom hilang: "+", ".join(miss))
   else:
    pred=[];actual=[];out=[]
    for _,row in df.iterrows():
     pr,_=calc(matrix(float(row.home_xg),float(row.away_xg),0));vec=[pr["Home win"],pr["Draw"],pr["Away win"]];hg,ag=int(row.actual_home_goals),int(row.actual_away_goals);lab="H" if hg>ag else "D" if hg==ag else "A"
     pred.append(vec);actual.append(lab);out.append({"p_home_%":vec[0]*100,"p_draw_%":vec[1]*100,"p_away_%":vec[2]*100,"actual":lab,"top_pick_correct":("H" if vec[0]>=max(vec[1:]) else "D" if vec[1]>=vec[2] else "A")==lab})
    brier=sum(sum((p[i]-(1 if lab==["H","D","A"][i] else 0))**2 for i in range(3)) for p,lab in zip(pred,actual))/len(pred);res=pd.concat([df.reset_index(drop=True),pd.DataFrame(out)],axis=1)
    st.metric("Jumlah laga",len(df));st.metric("Top-pick accuracy",f"{res.top_pick_correct.mean()*100:.1f}%");st.metric("1X2 Brier score (lebih rendah lebih baik)",f"{brier:.4f}")
    st.dataframe(res,use_container_width=True);st.download_button("Download hasil backtest",res.to_csv(index=False),"backtest_results.csv","text/csv")
  except Exception as e:st.error(f"CSV error: {e}")
with tabs[4]:
 st.subheader("Cara kerja dan keterbatasan")
 st.markdown("""
**Pipeline:** screenshot → OpenRouter Vision OCR → verifikasi manual → input statistik → expected goals → matriks Poisson/Dixon-Coles → 1X2, totals, BTTS, skor dan Asian Handicap → AI menjelaskan output.

**Poisson:** `P(h,a) = Pois(h; λhome) × Pois(a; λaway)`. Asian handicap quarter-line dibagi ke dua half-line berdekatan; output adalah probabilitas settlement win/push/lose sisi home.

**Belum otomatis:** statistik tim live, xG provider, cedera, lineup, suspensi, cuaca, jadwal, perubahan odds, koreksi margin, kalibrasi, dan model terlatih. Formula rata-rata gol adalah pendekatan kasar. Gunakan sampel kompetisi/periode dan home-away yang sebanding. Backtesting perlu pemisahan waktu; akurasi top-pick saja tidak cukup.
""")
