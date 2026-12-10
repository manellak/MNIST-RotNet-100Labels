"""Diagnostic sans test : mêmes 80 labels d’apprentissage et 20 de validation par graine."""
import argparse
import copy,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets,transforms
from src.data import load_labeled_subset
from src.models import SmallCNN
from src.engine import set_seed
from src.protocol import ROOT, SEEDS, file_hash

def stats(x):
 return {'mean':float(x.mean()),'std':float(x.std(unbiased=False)),'rms':float(x.square().mean().sqrt()),
         'sample_norm_mean':float(x.norm(dim=1).mean()),'zero_fraction':float((x==0).float().mean()),
         'dead_dimensions':int((x==0).all(dim=0).sum()),'dimensions':x.shape[1],
         'min':float(x.min()),'max':float(x.max())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--output-dir',type=Path,default=Path('results/diagnostic_transfer30'))
    args=parser.parse_args()
    if args.epochs < 1:
     parser.error('Le nombre d’époques doit être positif.')
    RUN=ROOT/'results/nouvelle_campagne';OUT=args.output_dir.resolve()
    OUT.mkdir(parents=True,exist_ok=False)
    observed=sorted(set([0,args.epochs]+[e for e in (30,100,300) if e <= args.epochs]))
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    train=datasets.MNIST(ROOT/'data',train=True,download=False,transform=transforms.ToTensor())
    report={'scope':'Diagnostic exploratoire : aucun chargement ni évaluation du test. Validation de 20 labels, incluse dans les 100 ; caractéristiques préentraînées sans ces labels.',
            'protocol':{'seeds':[42,123,2026],'fit_per_class':8,'validation_per_class':2,'batch_size':20,'lr':.001,'epochs_observed':observed,
                        'variants':['raw_64','rms_64','standard_64','standard_conv_1568'],
                        'normalization_fit':'80 images seulement','selection':'aucun score test et aucune sélection finale'},'seeds':{}}

    for seed in SEEDS:
     subset,indices=load_labeled_subset(ROOT/f'splits/labels_seed{seed}.npz',train)
     x=torch.stack([subset[i][0] for i in range(100)])
     y=torch.tensor([subset[i][1] for i in range(100)])
     set_seed(seed);initial=SmallCNN(10);initial_head=copy.deepcopy(initial.classifier.state_dict())
     rotnet=SmallCNN(10);weights=torch.load(RUN/f'rotnet/seed{seed}/features.pt',map_location='cpu',weights_only=True)
     rotnet.features.load_state_dict(weights);rotnet.classifier.load_state_dict(initial_head);rotnet.eval();initial.eval()
     with torch.no_grad():
      raw=rotnet.features(x);conv=rotnet.features[:7](x);fresh=initial.features(x)
      initial_scores=rotnet(x);fresh_scores=initial(x)
     row={'label_indices':indices.tolist(),'features_sha256':file_hash(RUN/f'rotnet/seed{seed}/features.pt'),
          'features_initial_random':stats(fresh),'features_rotnet_64':stats(raw),'features_rotnet_conv':stats(conv),
          'initial_head_on_rotnet':{'loss':float(F.cross_entropy(initial_scores,y)),'logits_std':float(initial_scores.std(unbiased=False))},
          'initial_random_model':{'loss':float(F.cross_entropy(fresh_scores,y)),'logits_std':float(fresh_scores.std(unbiased=False))},
          'saved_models_on_100':{},'validation_experiments':{}}
     for method in ('B','C','D'):
      path=RUN/f'baseline_B/B_seed{seed}.pt' if method=='B' else RUN/f'transfer/{"C_gele" if method=="C" else "D_finetuning"}_seed{seed}/model.pt'
      model=SmallCNN(10);cp=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(cp['model_state_dict']);model.eval()
      with torch.no_grad():
       scores=model(x);feat=model.features(x)
      histpath=RUN/f'baseline_B/B_seed{seed}.json' if method=='B' else path.parent/'metrics.json'
      history=json.loads(histpath.read_text())['training_history']
      final=history[-1];previous=history[-6]
      row['saved_models_on_100'][method]={'loss_eval':float(F.cross_entropy(scores,y)),
           'accuracy_eval':float((scores.argmax(1)==y).float().mean()),'features':stats(feat),
           'online_last_epoch':final,'loss_drop_epochs25to30':previous['loss']-final['loss']}
     # Fixer la validation stratifiée ; aucun label supplémentaire au budget de 100.
     rng=np.random.default_rng(seed);fit_ids=[];val_ids=[]
     for digit in range(10):
      group=np.flatnonzero(y.numpy()==digit);rng.shuffle(group);fit_ids.extend(group[:8]);val_ids.extend(group[8:])
     fit_ids=torch.tensor(fit_ids);val_ids=torch.tensor(val_ids)
     row['fit_indices']=indices[fit_ids.numpy()].tolist();row['validation_indices']=indices[val_ids.numpy()].tolist()
     for variant in report['protocol']['variants']:
      values=conv if variant=='standard_conv_1568' else raw
      values=values.clone();fitted=values[fit_ids]
      if variant.startswith('standard'):
       mean=fitted.mean(0);std=fitted.std(0,unbiased=False);std=torch.where(std<1e-6,torch.ones_like(std),std)
       values=(values-mean)/std
      elif variant=='rms_64':values=values/fitted.square().mean().sqrt().clamp_min(1e-6)
      set_seed(seed);head=torch.nn.Linear(values.shape[1],10)
      if values.shape[1]==64:head.load_state_dict(initial_head)
      optimizer=torch.optim.Adam(head.parameters(),lr=.001)
      generator=torch.Generator().manual_seed(seed);snapshots=[]
      def measure(epoch):
       with torch.no_grad():
        fit_scores=head(values[fit_ids]);val_scores=head(values[val_ids])
       snapshots.append({'epoch':epoch,'fit_loss':float(F.cross_entropy(fit_scores,y[fit_ids])),
                         'fit_accuracy':float((fit_scores.argmax(1)==y[fit_ids]).float().mean()),
                         'validation_loss':float(F.cross_entropy(val_scores,y[val_ids])),
                         'validation_accuracy':float((val_scores.argmax(1)==y[val_ids]).float().mean())})
      measure(0)
      for epoch in range(1,args.epochs+1):
       for batch in torch.randperm(len(fit_ids),generator=generator).split(20):
        selected=fit_ids[batch];optimizer.zero_grad();loss=F.cross_entropy(head(values[selected]),y[selected]);loss.backward();optimizer.step()
       if epoch in observed:measure(epoch)
      row['validation_experiments'][variant]=snapshots
      print(seed,variant,[(s['epoch'],round(s['fit_accuracy']*100,1),round(s['validation_accuracy']*100,1)) for s in snapshots],flush=True)
     report['seeds'][str(seed)]=row
     (OUT/'diagnostic.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('Diagnostic enregistré sans utiliser le test.',flush=True)


if __name__ == "__main__":
    main()
