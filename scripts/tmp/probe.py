import io, zipfile, requests, re
import xml.etree.ElementTree as ET
r=requests.get('https://www.federalreserve.gov/datadownload/Output.aspx',params={'rel':'H41','filetype':'zip'},headers={'User-Agent':'Mozilla/5.0'},timeout=60)
z=zipfile.ZipFile(io.BytesIO(r.content))
f=z.open('H41_data.xml')
n=0; shown=0
for ev,el in ET.iterparse(f,events=('end',)):
    tag=el.tag.split('}')[-1]
    if tag=='Series':
        n+=1
        txt=' '.join((a.text or '') for a in el.iter() if a.tag.split('}')[-1] in ('AnnotationText','Annotation'))
        if 'Total assets' in txt and 'Wednesday' in txt and shown<12:
            shown+=1
            obs=[(o.attrib.get('TIME_PERIOD'),o.attrib.get('OBS_VALUE')) for o in el.iter() if o.tag.split('}')[-1]=='Obs']
            print('SERIES',dict(el.attrib)); print('  TXT',txt[:400]); print('  OBS',len(obs),obs[-3:])
        if n<=1:
            print('FIRST',dict(el.attrib)); print('  children',[c.tag.split('}')[-1] for c in el][:6]); print('  TXT', txt[:300])
        el.clear()
print('series total',n)
