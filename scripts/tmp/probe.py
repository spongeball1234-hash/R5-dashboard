import io, zipfile, json, requests, time
H={'User-Agent':'Mozilla/5.0'}
def show(name, fn):
    t=time.time()
    try:
        out=fn()
        print(f"== {name} OK {time.time()-t:.1f}s\n{out}\n")
    except Exception as e:
        print(f"== {name} FAIL {time.time()-t:.1f}s {type(e).__name__}: {e}\n")
def tga():
    r=requests.get('https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance',
        params={'filter':'record_date:gte:2026-11-20','sort':'-record_date','page[size]':'12'},headers=H,timeout=30)
    d=r.json()['data']
    return r.status_code, [(x['record_date'],x['account_type'],x.get('open_today_bal'),x.get('close_today_bal')) for x in d]
def rrp():
    r=requests.get('https://markets.newyorkfed.org/api/rp/reverserepo/propositions/search.json',params={'startDate':'2026-12-01','endDate':'2026-12-16'},headers=H,timeout=30)
    ops=r.json()['repo']['operations']
    return r.status_code, [(o.get('operationDate'),o.get('totalAmtAccepted'),o.get('operationType')) for o in ops[:6]]
def ddp():
    r=requests.get('https://www.federalreserve.gov/datadownload/Output.aspx',params={'rel':'H41','filetype':'zip'},headers=H,timeout=60)
    z=zipfile.ZipFile(io.BytesIO(r.content))
    names=z.namelist()
    out=[r.status_code,len(r.content),names]
    for n in names:
        b=z.read(n).decode('utf-8','replace')
        i=b.find('Total assets (less eliminations')
        out.append((n,len(b),b[:300].replace('\n',' | '), b[max(0,i-600):i+300].replace('\n',' | ') if i>=0 else 'no match'))
    return out
def fredg():
    r=requests.get('https://fred.stlouisfed.org/graph/fredgraph.csv',params={'id':'WALCL','cosd':'2026-09-01'},headers=H,timeout=60)
    return r.status_code, r.text[-200:]
def dbn():
    r=requests.get('https://api.db.nomics.world/v22/search',params={'q':'WALCL total assets federal reserve','limit':5},headers=H,timeout=30)
    return r.status_code, r.text[:800]
for n,f in [('tga',tga),('rrp',rrp),('ddp',ddp),('fredgraph',fredg),('dbnomics',dbn)]: show(n,f)
