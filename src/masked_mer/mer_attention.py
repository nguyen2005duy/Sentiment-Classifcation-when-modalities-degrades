"""CPU/task adapter for the official MER2024 attention-fusion baseline.

The cloned author's files are preserved. The sole runtime compatibility patch
replaces an unconditional CUDA allocation for a constant auxiliary loss with a
device-matched zero. Input encoders and fusion math remain the author's code.
"""
import importlib.util
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


class MERAttentionRegression(nn.Module):
    def __init__(self,dims,task='regression',num_classes=1):
        super().__init__()
        if task not in ('regression','classification'): raise ValueError(task)
        self.task = task
        base = ROOT/'third_party/MERTools/MER2024/toolkit/models'
        package_name = '_masked_mer_attention_vendor'
        package = types.ModuleType(package_name)
        package.__path__ = [str(base)]
        sys.modules[package_name] = package
        source_file = base/'attention.py'
        source = source_file.read_text()
        old = 'interloss = torch.tensor(0).cuda()'
        if source.count(old)!=1: raise RuntimeError('Upstream compatibility patch no longer matches; review required')
        source = source.replace(old,'interloss = features.new_zeros(())')
        name = package_name+'.attention'
        spec = importlib.util.spec_from_file_location(name,source_file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        exec(compile(source,str(source_file),'exec'),module.__dict__)
        args = SimpleNamespace(text_dim=dims[0],audio_dim=dims[1],video_dim=dims[2],
                               output_dim1=num_classes,output_dim2=1,dropout=.2,hidden_dim=32,grad_clip=1.,feat_type='utt')
        self.model = module.Attention(args)

    def forward(self,text,audio,video):
        # Explicit utterance-level adaptation; this baseline does not consume
        # the text token sequence as an LSTM like LMF/TFN do.
        batch = dict(texts=text.mean(dim=1),audios=audio.squeeze(1),videos=video.squeeze(1))
        features,emotion,value,_ = self.model(batch)
        return {'M':value if self.task=='regression' else emotion,'Feature_f':features}
