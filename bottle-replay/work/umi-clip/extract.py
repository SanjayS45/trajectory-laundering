from pathlib import Path
from fractions import Fraction
import json, sys, wave
import av
import numpy as np
from PIL import Image, ImageDraw
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from mcap.reader import make_reader

ROOT=Path(__file__).resolve().parent
VIDEO={'/headset/camera/headcam/left':('head',760), '/right/camera/video':('right',450), '/left/camera/video':('left',450)}
def inspect_chunk(path):
    out=ROOT/path.name.split('_')[-2]
    out.mkdir(exist_ok=True)
    if (out/'meta.json').exists(): return
    pool=descriptor_pool.DescriptorPool()
    classes={}
    def unpack(schema,msg):
        if schema.name not in classes:
            for f in descriptor_pb2.FileDescriptorSet.FromString(schema.data).file:
                try: pool.FindFileByName(f.name)
                except KeyError: pool.Add(f)
            classes[schema.name]=message_factory.GetMessageClass(pool.FindMessageTypeByName(schema.name))
        return classes[schema.name].FromString(msg.data)
    cams={key:[] for key,w in VIDEO.values()}
    codecs={}
    rows={'pose':[],'left':[],'right':[]}
    aud=[]; events=[]
    def store_frame(frame,k,width):
        if frame.pts is None: raise RuntimeError('missing pts')
        t=frame.pts
        images=cams[k]
        if images and t-images[-1][0]<39_000_000:return
        h=round(frame.height*width/frame.width)
        dest=f'{k}-{len(images):05}.jpg'
        frame.reformat(width=width,height=h,format='rgb24').to_image().save(out/dest,quality=88)
        images.append((t,dest))
    topics=[*VIDEO,'/audio/mic','/tracking/poses','/left/sensors','/right/sensors','/session/events']
    with path.open('rb') as fh:
        for sch,ch,m in make_reader(fh).iter_messages(topics=topics,log_time_order=False):
            t=m.log_time
            if ch.topic in VIDEO:
                k,width=VIDEO[ch.topic]
                if k not in codecs:
                    codecs[k]=av.CodecContext.create('hevc','r')
                    codecs[k].thread_count=2
                proto=unpack(sch,m)
                assert proto.format in ['h265','hevc']
                pkt=av.Packet(proto.data); pkt.pts=t; pkt.time_base=Fraction(1,1000000000)
                try: frames=codecs[k].decode(pkt)
                except av.error.InvalidDataError: continue
                for frame in frames:store_frame(frame,k,width)
            elif ch.topic=='/audio/mic':
                p=unpack(sch,m)
                assert (p.format,p.sample_rate,p.number_of_channels)==('pcm-s16',48000,1)
                aud.append((t,np.frombuffer(p.data,dtype='<i2')))
            elif ch.topic=='/tracking/poses':
                o=json.loads(m.data); row=[t]
                for side in ['left','right']:
                    a=o.get(side) or {}; row.extend([a.get(k,np.nan) for k in ['x','y','z']]+[a.get('locked',False)])
                rows['pose'].append(row)
            elif ch.topic=='/session/events':events.append([t,json.loads(m.data)])
            else:
                side=ch.topic.split('/')[1]
                a=json.loads(m.data)
                rows[side].append([t,*a['forceN'],*a['encodersDeg']])
    for topic,(key,width) in VIDEO.items():
        if key not in codecs:continue
        for frame in codecs[key].decode(None): store_frame(frame,key,width)
    for k in cams:cams[k].sort()
    aud.sort(key=lambda pair:pair[0])
    audio_start=aud[0][0]
    samples=np.zeros(round((aud[-1][0]-audio_start)*48e-6)+len(aud[-1][1]),dtype='<i2')
    for t,s in aud:
        idx=round((t-audio_start)*48e-6)
        samples[idx:idx+len(s)]=s
    with wave.open(str(out/'audio.wav'),'wb') as f:
        f.setparams((1,2,48000,0,'NONE','')); f.writeframes(samples.tobytes())
    for key,row in rows.items():np.save(out/(key+'.npy'),np.array(sorted(row,key=lambda x:x[0]),dtype=np.float64))
    preview=Image.new('RGB',(800,3*150))
    draw=ImageDraw.Draw(preview)
    for i,k in enumerate(['head','left','right']):
        images=cams[k]
        if not images:continue
        for j in range(4):
            t,name=images[int((.08+j*.27)*(len(images)-1))]
            im=Image.open(out/name); im.thumbnail((196,125))
            preview.paste(im,(j*200,i*150));draw.text((j*200,i*150+125),f'{k} {(t-audio_start)/1e9:.1f}s',fill='white')
    preview.save(out/'contact.jpg')
    (out/'meta.json').write_text(json.dumps(dict(cams=cams,audio_start=audio_start,events=events)))
    print(out.name, len(samples)/48000, 'events',events,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]: inspect_chunk(Path(name))
