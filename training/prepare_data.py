"""Convert the TCGA-LGG TIFF folder into one array file.

Usage: python training/prepare_data.py --root path/to/kaggle_3m --out work
The patient split used in the project is stored in training/split.json and is reproduced here.
"""
import argparse,glob,os,re,json,numpy as np
from PIL import Image
ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True); ap.add_argument('--out',default='work'); args=ap.parse_args()
root=args.root; os.makedirs(args.out,exist_ok=True)
pats=sorted(d for d in os.listdir(root) if d.startswith('TCGA'))
X,Y,P,S=[],[],[],[]
for i,p in enumerate(pats):
    fs=[f for f in glob.glob(f'{root}/{p}/*.tif') if not f.endswith('_mask.tif')]
    fs.sort(key=lambda f:int(re.findall(r'_(\d+)\.tif$',f)[0]))
    for f in fs:
        im=np.array(Image.open(f).convert('RGB')); m=np.array(Image.open(f[:-4]+'_mask.tif'))
        if m.ndim==3:m=m[...,0]
        X.append(im.transpose(2,0,1)); Y.append((m>127).astype(np.uint8)); P.append(i); S.append(int(re.findall(r'_(\d+)\.tif$',f)[0]))
np.savez(os.path.join(args.out,'lgg.npz'),X=np.stack(X),Y=np.stack(Y),P=np.array(P),S=np.array(S),names=np.array(pats))
r=np.random.RandomState(42).permutation(len(pats))
split={'test':sorted(pats[i] for i in r[:22]),'val':sorted(pats[i] for i in r[22:33]),'train':sorted(pats[i] for i in r[33:])}
json.dump(split,open(os.path.join(args.out,'split.json'),'w'),indent=1)
P=np.array(P);Y=np.stack(Y)
for k,v in split.items():
    idx=np.isin(P,[pats.index(n) for n in v]); print(k,len(v),'patients',idx.sum(),'slices',int((Y[idx].sum((1,2))>0).sum()),'tumour slices')
print(np.stack(X).shape)
