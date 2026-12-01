"""One-time: write the model weights alone (no optimizer state) from the 17.8 GB Lightning ckpt."""
import sys, torch
sys.path.insert(0, '.')
from model import GPT2Model, SimpleTokenizer  # noqa: F401 -- needed to unpickle tokenizer.pt

data = sys.argv[1] if len(sys.argv) > 1 else 'random-walks'
ckpt = torch.load(f'ckpts/{data}/model.ckpt', map_location='cpu', mmap=True)
print('checkpoint keys:', list(ckpt.keys()))
state_dict = {k: v.clone() for k, v in ckpt['state_dict'].items()}
print(f'{len(state_dict)} tensors, {sum(v.numel() for v in state_dict.values())/1e9:.3f}B elements')
# check it loads strictly into the architecture utils.load_model builds
tok = torch.load(f'data/{data}/tokenizer.pt')
model = GPT2Model(tok, vocab_size=len(tok.word_to_id), n_embd=1600, n_layer=48, n_head=25)
model.load_state_dict(state_dict, strict=True)
torch.save(state_dict, f'ckpts/{data}/weights.pt')
print('saved', f'ckpts/{data}/weights.pt')
