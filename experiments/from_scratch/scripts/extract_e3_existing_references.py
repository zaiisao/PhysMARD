#!/usr/bin/env python3
"""Select matching existing native CFG=1 reference metrics for E3."""
import argparse,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=json.loads(a.input.read_text())
 out={'source_artifact':str(a.input),'experiment':d.get('experiment'),'panel_size':d.get('panel_size'),
  'seeds':d.get('seeds'),'reference_conditions':'Native original pretrained MARDM at CFG=1 and recorded/frozen-AE references from the existing cfg_origin evaluation.',
  'settings_provenance':{'cfg_scale':'1.0 entry in cfg_origin_dose_response.json',
    'outer_MAR_iterations':18,'inner_DDPM_steps':50,'temperature':1.0,
    'settings_note':'Use only as descriptive existing references. These are not regenerated in the E3 screen; panel and seed match the established 64-motion study.'},
  'original_pretrained_physical_cfg1':d['physical_metrics']['Original_pretrained']['1.0'],
  'original_pretrained_semantic_cfg1':d['semantic_metrics']['Original_pretrained']['1.0'],
  'recorded_and_frozen_AE_references':d['reference_distributions_from_corrected_phase8d'],
  'native_baseline_reproduction':d.get('native_baseline_reproduction'),
  'bootstrap_provenance':d.get('bootstrap')}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'out':str(a.out),'panel_size':out['panel_size'],'seeds':out['seeds']},indent=2))
if __name__=='__main__':main()
