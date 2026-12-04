# VIEW POLICY
# ------------------------------------------------------------

from pathlib import Path
import json
import re
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
CANDIDATES = [HERE / "Q World Results" / "Q 625",               
              HERE.parent / "Q World Results" / "Q 625"]     


def latest_run():
    runs = [p for c in CANDIDATES if c.is_dir() for p in c.iterdir() if (p / "q_table.npy").exists()]
    if not runs:
        raise SystemExit("No run with a q_table.npy found. Train first: python q_625.py")
    return max(runs, key=lambda p: p.name)                  


def gems_last_100(folder):                                      # read from summary.txt, if it's there
    summary = folder / "summary.txt"
    if not summary.exists():
        return None
    m = re.search(r"last 100 episodes:\s*([\d.]+)", summary.read_text(encoding="utf-8"))
    return float(m.group(1)) if m else None


def write_viewer(folder):
    folder = Path(folder)
    Q = np.load(folder / "q_table.npy")
    n = round(Q.shape[0] ** 0.25)
    if n ** 4 != Q.shape[0] or Q.shape[1] != 5:
        raise SystemExit(f"Expected a Q-625 style table (size^4 rows x 5 actions), got {Q.shape}.")
    data = {"n": n, "run": folder.name, "gems": gems_last_100(folder),
            "q": np.round(Q, 4).tolist()}
    page = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    out = folder / "policy_viewer.html"
    out.write_text(page, encoding="utf-8")
    return out


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Q-625 policy viewer</title>
<style>
/* VOICE work: a lab readout of one learned policy
   IDEA the Q World grid itself, as the GIFs draw it: grey floor, green gem, red agent
   PICTURE a large board of greedy arrows on a viridis heatmap of max Q, with the greedy path traced
   COLOUR white ground, cobalt strip, viridis heatmap (matches policy.png), gem green, agent red for faults
   TYPE Arial throughout
   LAYOUT laptop: strip on top, board left, readout and 25 small boards right; phone: stacked */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0d1015);--ink:light-dark(#14161a,#e9ebef);--mute:light-dark(#5b6070,#9aa1b0);--line:light-dark(#d9dbe0,#2a2f3a);--lo:light-dark(#eef1fb,#18202f);--hi:light-dark(#1240e0,#6f95ff);--strip:light-dark(#1240e0,#0f2a8a);--gem:#3caa46;--bad:#e63939;--panel:light-dark(#f6f7fa,#141820)}
:root[data-theme=light]{color-scheme:light}
:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);font:16px/1.5 Arial,Helvetica,sans-serif;overflow-x:clip}
.strip{background:var(--strip);color:#fff;padding:22px max(4vw,16px);display:flex;flex-wrap:wrap;gap:14px 40px;align-items:flex-end;justify-content:space-between}
h1{font:600 clamp(30px,4vw,44px)/1.05 Arial,Helvetica,sans-serif;letter-spacing:-.02em;margin:0}
main{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:clamp(20px,3vw,40px);padding:clamp(20px,3vw,36px) max(4vw,16px);max-width:1320px;margin:0 auto}
.board{aspect-ratio:1;width:100%;max-width:640px}
.board svg{width:100%;height:100%;display:block}
.cell{cursor:pointer}
.cell:focus{outline:none}
.cell:focus-visible rect.bg{stroke:var(--ink);stroke-width:3}
h2{font:600 20px/1.2 Arial,Helvetica,sans-serif;margin:0 0 10px}
.note{color:var(--mute);font-size:14px;margin:0 0 14px}
.read{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:16px;margin-bottom:22px}
.qrow{display:grid;grid-template-columns:4.2em minmax(0,1fr) 3.6em;gap:10px;align-items:center;font-size:14px;margin:5px 0}
.qbar{height:16px;background:var(--lo);border-radius:3px;overflow:hidden}
.qbar i{display:block;height:100%}
.qrow.best{font-weight:600}
.qrow em{font-style:normal;text-align:right;font-variant-numeric:tabular-nums}
.tag{font-size:15px;margin-top:12px}
.minis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px}
.mini{border:2px solid transparent;border-radius:5px;padding:2px;background:none;cursor:pointer;color:inherit;font:inherit}
.mini svg{display:block;width:100%;aspect-ratio:1}
.mini.on{border-color:var(--ink)}
.mini:focus-visible{outline:3px solid var(--hi);outline-offset:1px}
.key{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--mute);margin-top:14px}
.key i{display:inline-block;width:12px;height:12px;vertical-align:-1px;margin-right:6px;border-radius:2px}
#cbar{display:flex;align-items:center;gap:8px;font-variant-numeric:tabular-nums;white-space:nowrap}
#cbar b{display:inline-block;width:140px;height:12px;border-radius:2px}
@media(max-width:760px){main{grid-template-columns:minmax(0,1fr)}.board{margin:0 auto}}
@media(prefers-reduced-motion:no-preference){.path{transition:opacity .2s}}
</style></head><body>
<header class="strip">
 <h1>Q-625 learned policy</h1>
</header>
<main>
 <section>
  <div class="board" id="board"></div>
  <div class="key">
   <span id="cbar"></span>
   <span><i style="background:var(--gem)"></i>gem</span>
   <span><i style="background:var(--bad)"></i>agent and greedy path</span>
   <span><i style="border:2px solid var(--bad)"></i>greedy move not towards the gem</span>
  </div>
 </section>
 <section>
  <h2 id="cellTitle">Cell</h2>
  <div class="read" id="read"></div>
  <div class="minis" id="minis"></div>
 </section>
</main>
<script>
{
const D=__DATA__;
const n=D.n,Q=D.q,NAMES=["stay","up","down","left","right"],DR=[0,-1,1,0,0],DC=[0,0,0,-1,1];
const S=(ar,ac,gr,gc)=>((ar*n+ac)*n+gr)*n+gc;
const clip=v=>Math.min(Math.max(v,0),n-1);
const argmax=a=>{let b=0;for(let i=1;i<a.length;i++)if(a[i]>a[b])b=i;return b};
const toward=(ar,ac,gr,gc,a)=>{const d=Math.abs(ar-gr)+Math.abs(ac-gc),r=clip(ar+DR[a]),c=clip(ac+DC[a]);return Math.abs(r-gr)+Math.abs(c-gc)===d-1};
let lo=Infinity,hi=-Infinity,qmax=0,bad=0,total=0;
for(let ar=0;ar<n;ar++)for(let ac=0;ac<n;ac++)for(let gr=0;gr<n;gr++)for(let gc=0;gc<n;gc++){
 if(ar===gr&&ac===gc)continue;const q=Q[S(ar,ac,gr,gc)],v=Math.max(...q);
 lo=Math.min(lo,v);hi=Math.max(hi,v);qmax=Math.max(qmax,v);total++;if(!toward(ar,ac,gr,gc,argmax(q)))bad++}
const VIR=[[68,1,84],[72,40,120],[62,74,137],[49,104,142],[38,130,142],[31,158,137],[53,183,121],[109,205,89],[180,222,44],[253,231,37]];
const heat=t=>{t=Math.min(Math.max(t,0),1)*(VIR.length-1);const i=Math.min(Math.floor(t),VIR.length-2),f=t-i,a=VIR[i],b=VIR[i+1];return `rgb(${a.map((x,k)=>Math.round(x+(b[k]-x)*f)).join(",")})`};
const tOf=v=>(v-lo)/((hi-lo)||1);
const shade=v=>heat(tOf(v));
const dark=()=>{const t=document.documentElement.dataset.theme;return t?t==="dark":matchMedia("(prefers-color-scheme: dark)").matches};
const arrowInk=v=>tOf(v)>0.62?"#14161a":"#fff";
let gem=[0,0],agent=[4,0];
document.getElementById("cbar").innerHTML=`max Q <span>${lo.toFixed(2)}</span><b style="background:linear-gradient(90deg,${VIR.map(c=>`rgb(${c})`).join(",")})"></b><span>${hi.toFixed(2)}</span>`;
function arrow(a,x,y,s,ink,w){
 if(a===0)return `<circle cx="${x}" cy="${y}" r="${s*.09}" style="fill:${ink}"/>`;
 const dx=DC[a]*s*.26,dy=DR[a]*s*.26,h=s*.14,px=-dy/(s*.26)*h,py=dx/(s*.26)*h,ux=dx/(s*.26),uy=dy/(s*.26);
 const tx=x+dx,ty=y+dy,bx=tx-ux*h*1.3,by=ty-uy*h*1.3;
 return `<path d="M${x-dx} ${y-dy}L${bx} ${by}" style="stroke:${ink};stroke-width:${w};stroke-linecap:round"/><path d="M${tx} ${ty}L${bx+px} ${by+py}L${bx-px} ${by-py}Z" style="fill:${ink}"/>`}
function gemMark(x,y,s){return `<path d="M${x} ${y-s*.3}L${x+s*.3} ${y}L${x} ${y+s*.3}L${x-s*.3} ${y}Z" style="fill:var(--gem)"/>`}
function path(gr,gc,ar,ac){const pts=[[ar,ac]],seen=new Set([ar*n+ac]);
 while(!(ar===gr&&ac===gc)&&pts.length<=n*n){const a=argmax(Q[S(ar,ac,gr,gc)]);ar=clip(ar+DR[a]);ac=clip(ac+DC[a]);pts.push([ar,ac]);const k=ar*n+ac;if(seen.has(k))break;seen.add(k)}
 return pts}
function drawBoard(){
 const s=100,W=n*s,[gr,gc]=gem;let out="",top="";
 for(let r=0;r<n;r++)for(let c=0;c<n;c++){
  const x=c*s,y=r*s,cx=x+s/2,cy=y+s/2;
  if(r===gr&&c===gc){out+=`<g><rect class="bg" x="${x}" y="${y}" width="${s}" height="${s}" style="fill:var(--panel);stroke:var(--line)"/>${gemMark(cx,cy,s)}</g>`;continue}
  const q=Q[S(r,c,gr,gc)],v=Math.max(...q),a=argmax(q),ok=toward(r,c,gr,gc,a);
  out+=`<g class="cell" tabindex="0" role="button" aria-label="Agent at row ${r}, column ${c}: ${NAMES[a]}" data-r="${r}" data-c="${c}"><rect class="bg" x="${x}" y="${y}" width="${s}" height="${s}" style="fill:${shade(v)};stroke:var(--bg);stroke-width:2"/>${ok?"":`<rect x="${x+5}" y="${y+5}" width="${s-10}" height="${s-10}" rx="4" style="fill:none;stroke:var(--bad);stroke-width:4"/>`}</g>`;
  top+=arrow(a,cx,cy,s,arrowInk(v),7)}
 if(!(agent[0]===gr&&agent[1]===gc)){
  const p=path(gr,gc,agent[0],agent[1]).map(([r,c])=>`${c*s+s/2},${r*s+s/2}`).join(" ");
  out+=`<polyline class="path" points="${p}" style="fill:none;stroke:var(--bad);stroke-width:14;stroke-linejoin:round;stroke-linecap:round;opacity:.45;pointer-events:none"/>`;
  out+=`<circle cx="${agent[1]*s+s/2}" cy="${agent[0]*s+s/2}" r="${s*.2}" style="fill:var(--bad);stroke:#fff;stroke-width:3;pointer-events:none"/>`}
 out+=`<g style="pointer-events:none">${top}</g>`;
 document.getElementById("board").innerHTML=`<svg viewBox="0 0 ${W} ${W}" role="img" aria-label="Policy for gem at row ${gr}, column ${gc}">${out}</svg>`;
 for(const g of document.querySelectorAll("#board .cell")){
  g.addEventListener("click",()=>{agent=[+g.dataset.r,+g.dataset.c];render(`[data-r="${g.dataset.r}"][data-c="${g.dataset.c}"]`)});
  g.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();g.dispatchEvent(new Event("click"))}})}}
function drawRead(){
 const [gr,gc]=gem,[ar,ac]=agent,t=document.getElementById("cellTitle"),el=document.getElementById("read");
 if(ar===gr&&ac===gc){t.textContent=`Gem at row ${gr}, column ${gc}`;el.innerHTML=`<p class="note" style="margin:0">The agent is never on the gem: a new gem appears the moment one is picked up. Click any other cell.</p>`;return}
 const q=Q[S(ar,ac,gr,gc)],b=argmax(q),steps=path(gr,gc,ar,ac),reach=steps.at(-1)[0]===gr&&steps.at(-1)[1]===gc,dist=Math.abs(ar-gr)+Math.abs(ac-gc);
 t.textContent=`Agent at (${ar}, ${ac}), gem at (${gr}, ${gc})`;
 el.innerHTML=NAMES.map((nm,a)=>`<div class="qrow${a===b?" best":""}"><span>${nm}</span><div class="qbar"><i style="width:${Math.max(0,q[a])/qmax*100}%;background:${heat(q[a]/qmax)}"></i></div><em>${q[a].toFixed(3)}</em></div>`).join("")+
 `<div class="tag">Current greedy move: <b>${NAMES[b]}</b>. Shortest path: <b>${dist} step${dist===1?"":"s"}</b>.</div>`}
function drawMinis(){
 const s=20,W=n*s;
 document.getElementById("minis").innerHTML=Array.from({length:n*n},(_,i)=>{const gr=Math.floor(i/n),gc=i%n;let o="",nb=0;
  for(let r=0;r<n;r++)for(let c=0;c<n;c++){const x=c*s,y=r*s;
   if(r===gr&&c===gc){o+=`<rect x="${x}" y="${y}" width="${s}" height="${s}" style="fill:var(--panel)"/>${gemMark(x+s/2,y+s/2,s)}`;continue}
   const q=Q[S(r,c,gr,gc)],v=Math.max(...q),a=argmax(q),ok=toward(r,c,gr,gc,a);if(!ok)nb++;
   o+=`<rect x="${x}" y="${y}" width="${s}" height="${s}" style="fill:${shade(v)};stroke:var(--bg);stroke-width:.8"/>${ok?"":`<rect x="${x+1.5}" y="${y+1.5}" width="${s-3}" height="${s-3}" style="fill:none;stroke:var(--bad);stroke-width:2.2"/>`}${arrow(a,x+s/2,y+s/2,s,arrowInk(v),1.6)}`}
  return `<button class="mini${gr===gem[0]&&gc===gem[1]?" on":""}" data-i="${i}" aria-label="Gem at row ${gr}, column ${gc}${nb?`, ${nb} off-course cells`:""}"><svg viewBox="0 0 ${W} ${W}">${o}</svg></button>`}).join("");
 for(const b of document.querySelectorAll(".mini"))b.addEventListener("click",()=>{const i=+b.dataset.i;gem=[Math.floor(i/n),i%n];render()})}
function render(focusSel){drawBoard();drawRead();drawMinis();if(focusSel)document.querySelector("#board "+focusSel)?.focus()}
document.addEventListener("keydown",e=>{const m={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];if(!m)return;e.preventDefault();
 agent=[clip(agent[0]+m[0]),clip(agent[1]+m[1])];render(`[data-r="${agent[0]}"][data-c="${agent[1]}"]`)});
const mq=matchMedia("(prefers-color-scheme: dark)");mq.addEventListener?.("change",()=>render());
new MutationObserver(()=>render()).observe(document.documentElement,{attributes:true,attributeFilter:["data-theme"]});
render();
}
</script>
</body></html>
"""


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run()
    out = write_viewer(folder)
    print(f"Open in a browser: {out}")
