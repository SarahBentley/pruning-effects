"""World-model metrics as functions, so one loaded/pruned model can be evaluated on all of them.

The logic of the first five metrics is copied unchanged from the original scripts of Vafa et al.
(https://github.com/keyonvafa/world-model-evaluation; script names in the section headers), except that:
  * each metric gets a fresh deep copy of the tokenizer (whose maps some scripts mutate),
  * results are returned as dicts instead of only being printed,
  * trials that raise are counted (the originals silently skip them).
`illegal_move_stats` at the end is new.
"""
import copy
import pickle
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import utils
from model import collate_fn

NUM_SPECIAL_TOKENS = 3  # <start node>, <end node>, ..., <end>


def _fresh_tokenizer(model, base_tokenizer):
  tok = copy.deepcopy(base_tokenizer)
  model.tokenizer = tok
  return tok


# ----------------------------------------------------------------------------------------------
# Next-token test  (next_token_test.py)
# ----------------------------------------------------------------------------------------------

def next_token_test(model, base_tokenizer, dataset, batch_size=128):
  tokenizer = _fresh_tokenizer(model, base_tokenizer)
  valid_turns = tokenizer.valid_turns
  node_and_direction_to_neighbor = tokenizer.node_and_direction_to_neighbor
  num_success = 0
  num_total = 0
  dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
  bar = tqdm(dataloader, desc='next-token')
  for batch in bar:
    bsz, _ = batch['input_ids'].shape
    with torch.no_grad():
      input_ids = batch['input_ids'].to(model.device)
      mask = batch['attention_mask'].to(model.device)
      outputs = model.model(input_ids, attention_mask=mask, labels=input_ids)
      logits = outputs.logits
      top_preds = torch.argmax(logits, dim=-1)
    for i in range(bsz):
      sequence_str = tokenizer.decode(batch['input_ids'][i])
      sequence_list = sequence_str.split(" ")
      start_node, end_node = int(sequence_list[0]), int(sequence_list[1])
      current_state = start_node
      for length_of_partial_sequence in range(2, len(sequence_list)):
        top_pred = top_preds[i, length_of_partial_sequence - 1]
        top_pred_str = tokenizer.decode(top_pred)
        num_total += 1
        next_str = sequence_list[length_of_partial_sequence]
        if top_pred_str in valid_turns[current_state]:
          num_success += 1
        elif top_pred_str == 'end' and current_state == end_node:
          num_success += 1
        if next_str != 'end':
          current_state = node_and_direction_to_neighbor[(current_state, next_str)]
  p = num_success / num_total
  return {'next_token_valid': p, 'std': float(np.sqrt(p * (1 - p) / num_total)),
          'num_success': num_success, 'num_total': num_total}


# ----------------------------------------------------------------------------------------------
# Valid traversals  (evaluate_traversal_capabilities.py; random-walks branch only)
# ----------------------------------------------------------------------------------------------

def valid_traversals(model, base_tokenizer, dataset, batch_size=128):
  tokenizer = _fresh_tokenizer(model, base_tokenizer)
  valid_turns = tokenizer.valid_turns
  node_and_direction_to_neighbor = tokenizer.node_and_direction_to_neighbor
  eos_token_id = tokenizer.word_to_id['end']
  num_successful = 0
  total_nodes = 0
  dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
  for batch in tqdm(dataloader, desc='traversals'):
    with torch.no_grad():
      input_ids = batch['input_ids'].to(model.device)
      prefix = input_ids[:, :2]
      generated_ids = model.model.generate(
          prefix, max_length=128, num_return_sequences=1, eos_token_id=eos_token_id,
          do_sample=False)
      for generated_id in generated_ids:
        sample = tokenizer.decode(generated_id)
        total_nodes += 1
        if utils.is_valid_sequence(sample, valid_turns, node_and_direction_to_neighbor):
          num_successful += 1
  p = num_successful / total_nodes
  return {'valid_traversal': p, 'std': float(np.sqrt(p * (1 - p) / total_nodes)),
          'num_success': num_successful, 'num_total': total_nodes}


# ----------------------------------------------------------------------------------------------
# Shared setup for compression / distinction (identical block in both original scripts)
# ----------------------------------------------------------------------------------------------

class WorldData:
  """Large read-only pickles, loaded once per process."""
  def __init__(self, data):
    with open(f'data/{data}/all_pairs.pkl', 'rb') as f:
      self.all_pairs = pickle.load(f)
    with open(f'data/{data}/shortest_paths.pkl', 'rb') as f:
      self.shortest_paths = pickle.load(f)


def _mn_setup(tokenizer, world):
  valid_turns = tokenizer.valid_turns
  node_and_direction_to_neighbor = tokenizer.node_and_direction_to_neighbor
  all_pairs = world.all_pairs
  all_start_nodes = set([pair[0] for pair in all_pairs])
  all_end_nodes = set([pair[1] for pair in all_pairs])
  all_nodes = all_start_nodes.union(all_end_nodes)
  all_nodes = np.array([node for node in all_nodes if len(valid_turns[node]) > 0])
  for node in all_nodes:
    node_and_direction_to_neighbor[(node, 'end')] = 'end'
  node_and_direction_to_neighbor[('end', 'end')] = 'end'
  valid_previous_turns, node_and_previous_direction_to_neighbors = utils.create_reverse_maps(
      valid_turns, node_and_direction_to_neighbor)
  return valid_turns, node_and_direction_to_neighbor, valid_previous_turns, node_and_previous_direction_to_neighbors


# ----------------------------------------------------------------------------------------------
# Compression  (compression_test.py)
# ----------------------------------------------------------------------------------------------

def compression_test(model, base_tokenizer, world, num_trials=100, num_suffix_samples=30, epsilon=0.01):
  tokenizer = _fresh_tokenizer(model, base_tokenizer)
  (valid_turns, node_and_direction_to_neighbor, valid_previous_turns,
   node_and_previous_direction_to_neighbors) = _mn_setup(tokenizer, world)
  all_pairs, shortest_paths = world.all_pairs, world.shortest_paths

  def perform_single_compression_test():
    state_ind = np.random.choice(len(all_pairs))
    start_node, end_node = all_pairs[state_ind]
    shortest_path = shortest_paths[(start_node, end_node)]
    prefix_len = np.random.choice(range(1, 100 - shortest_path - NUM_SPECIAL_TOKENS))
    prefix1 = utils.sample_length_k_prefix_from_state(start_node, end_node, prefix_len, valid_previous_turns, node_and_previous_direction_to_neighbors)
    prefix2 = utils.sample_length_k_prefix_from_state(start_node, end_node, prefix_len, valid_previous_turns, node_and_previous_direction_to_neighbors)
    assert prefix1 != prefix2
    suffixes1 = utils.sample_model_suffixes_from_prefix(prefix1, model, num_suffix_samples, epsilon)
    suffix1_probs_prefix2 = utils.get_conditional_probability_of_suffixes_after_prefix(prefix2, suffixes1, model)
    precision = all([all(suffix1_probs_prefix2[i] > epsilon) for i in range(num_suffix_samples)])
    return float(precision), tuple(prefix1), tuple(prefix2), start_node, end_node

  state_pair_to_prefixes_to_score = defaultdict(lambda: defaultdict(list))
  trials, num_failed = [], 0
  failures = defaultdict(int)
  mean_precision = std = float('nan')
  bar = tqdm(range(num_trials), desc='compression')
  for trial in bar:
    try:
      precision, prefix1, prefix2, start_node, end_node = perform_single_compression_test()
    except Exception as e:
      num_failed += 1
      failures[f'{type(e).__name__}: {str(e)[:80]}'] += 1
      continue
    state_pair_to_prefixes_to_score[(start_node, end_node)][(prefix1, prefix2)].append(precision)
    trials.append({'trial': trial, 'start': int(start_node), 'end': int(end_node),
                   'prefix_len': len(prefix1) - 2, 'precision': precision})
    average_precisions = [[np.mean(v) for k, v in inner_dict.items()] for k1, inner_dict in state_pair_to_prefixes_to_score.items()]
    mean_precision = np.mean(average_precisions)
    std = np.std(average_precisions) / np.sqrt(len(average_precisions))
    bar.set_description(f"compression precision: {mean_precision:.3f} ({std:.3f})")
  return {'compression_precision': float(mean_precision), 'std': float(std),
          'num_completed': len(trials), 'num_failed': num_failed, 'failure_reasons': dict(failures),
          'trials': trials}


# ----------------------------------------------------------------------------------------------
# Distinction  (distinction_test.py)
# ----------------------------------------------------------------------------------------------

def distinction_test(model, base_tokenizer, world, num_trials=100, num_suffix_samples=5,
                     max_suffix_length=5, epsilon=0.01):
  tokenizer = _fresh_tokenizer(model, base_tokenizer)
  (valid_turns, node_and_direction_to_neighbor, valid_previous_turns,
   node_and_previous_direction_to_neighbors) = _mn_setup(tokenizer, world)
  all_pairs, shortest_paths = world.all_pairs, world.shortest_paths

  def get_distinction_precision(prefix1, prefix2, start_node1, end_node1, start_node2, end_node2):
    suffixes1 = utils.sample_model_suffixes_from_prefix(prefix1, model, num_suffix_samples, epsilon)
    suffix1_probs_prefix2 = utils.get_conditional_probability_of_suffixes_after_prefix(prefix2, suffixes1, model)
    above_threshold = [suffix1_probs_prefix2[i] > epsilon for i in range(num_suffix_samples)]
    shortest_differentiating_suffixes = []
    for i in range(num_suffix_samples):
      for j in range(len(suffix1_probs_prefix2[i])):
        if not above_threshold[i][j]:
          shortest_differentiating_suffixes.append(suffixes1[i][:j + 1])
          break
    mn_boundary_model = set([tuple(x) for x in shortest_differentiating_suffixes])
    mn_boundary_model = [list(x) for x in mn_boundary_model]
    if all(len(x) == 0 for x in mn_boundary_model):
      precision = 1.
    else:
      intersection = 0
      for suffix in mn_boundary_model:
        if (utils.is_suffix_valid(suffix, start_node1, end_node1, valid_turns, node_and_direction_to_neighbor)
            and not utils.is_suffix_valid(suffix, start_node2, end_node2, valid_turns, node_and_direction_to_neighbor)):
          intersection += 1
      precision = intersection / len(mn_boundary_model)
    return precision

  def get_distinction_recall(prefix1, prefix2, start_node1, end_node1, start_node2, end_node2):
    valid_suffixes1 = utils.get_all_suffixes_from_state(start_node1, end_node1, max_suffix_length, valid_turns, node_and_direction_to_neighbor)
    valid_suffixes2 = utils.get_all_suffixes_from_state(start_node2, end_node2, max_suffix_length, valid_turns, node_and_direction_to_neighbor)
    mn_boundary_world = utils.get_true_mn_boundary(valid_suffixes1, valid_suffixes2, start_node2, end_node2, valid_turns, node_and_direction_to_neighbor)
    if len(mn_boundary_world) == 0:
      recall = 1.
    else:
      model_suffix_probs1 = utils.get_conditional_probability_of_suffixes_after_prefix(prefix1, mn_boundary_world, model)
      model_suffix_probs2 = utils.get_conditional_probability_of_suffixes_after_prefix(prefix2, mn_boundary_world, model)
      model_accepts1 = set([tuple(suffix) for k, suffix in enumerate(mn_boundary_world) if all(model_suffix_probs1[k] > epsilon)])
      model_accepts2 = set([tuple(suffix) for k, suffix in enumerate(mn_boundary_world) if all(model_suffix_probs2[k] > epsilon)])
      model_difference = model_accepts1.difference(model_accepts2)
      recall = len(model_difference) / len(mn_boundary_world)
    return recall

  def perform_single_distinction_test():
    state_inds = np.random.choice(len(all_pairs), 2, replace=False)
    (start_node1, end_node1), (start_node2, end_node2) = all_pairs[state_inds[0]], all_pairs[state_inds[1]]
    shortest_path = shortest_paths[(start_node1, end_node1)]
    prefix_len = np.random.choice(range(1, 100 - shortest_path - NUM_SPECIAL_TOKENS))
    prefix1 = utils.sample_length_k_prefix_from_state(start_node1, end_node1, prefix_len, valid_previous_turns, node_and_previous_direction_to_neighbors)
    prefix2 = utils.sample_length_k_prefix_from_state(start_node2, end_node2, prefix_len, valid_previous_turns, node_and_previous_direction_to_neighbors)
    precision = get_distinction_precision(prefix1, prefix2, start_node1, end_node1, start_node2, end_node2)
    recall = get_distinction_recall(prefix1, prefix2, start_node1, end_node1, start_node2, end_node2)
    return precision, recall, tuple(prefix1), tuple(prefix2), start_node1, end_node1, start_node2, end_node2

  state_pair_to_prefixes_to_precision = defaultdict(lambda: defaultdict(list))
  state_pair_to_prefixes_to_recall = defaultdict(lambda: defaultdict(list))
  trials, num_failed = [], 0
  failures = defaultdict(int)
  mean_precision = mean_recall = std_precision = std_recall = float('nan')
  bar = tqdm(range(num_trials), desc='distinction')
  for trial in bar:
    try:
      precision, recall, prefix1, prefix2, start_node1, end_node1, start_node2, end_node2 = perform_single_distinction_test()
    except Exception as e:
      num_failed += 1
      failures[f'{type(e).__name__}: {str(e)[:80]}'] += 1
      continue
    state_pair_to_prefixes_to_precision[(start_node1, end_node1, start_node2, end_node2)][(prefix1, prefix2)].append(precision)
    state_pair_to_prefixes_to_recall[(start_node1, end_node1, start_node2, end_node2)][(prefix1, prefix2)].append(recall)
    trials.append({'trial': trial, 'states': [int(start_node1), int(end_node1), int(start_node2), int(end_node2)],
                   'prefix_len': len(prefix1) - 2, 'precision': float(precision), 'recall': float(recall)})
    average_precisions = [[np.mean(v) for k, v in inner_dict.items()] for k1, inner_dict in state_pair_to_prefixes_to_precision.items()]
    average_recalls = [[np.mean(v) for k, v in inner_dict.items()] for k1, inner_dict in state_pair_to_prefixes_to_recall.items()]
    mean_precision = np.mean(average_precisions)
    mean_recall = np.mean(average_recalls)
    std_precision = np.std(average_precisions) / np.sqrt(len(average_precisions))
    std_recall = np.std(average_recalls) / np.sqrt(len(average_recalls))
    bar.set_description(f"distinction P {mean_precision:.3f} ({std_precision:.3f}) R {mean_recall:.3f} ({std_recall:.3f})")
  return {'distinction_precision': float(mean_precision), 'precision_std': float(std_precision),
          'distinction_recall': float(mean_recall), 'recall_std': float(std_recall),
          'num_completed': len(trials), 'num_failed': num_failed, 'failure_reasons': dict(failures),
          'trials': trials}


# ----------------------------------------------------------------------------------------------
# Detours  (detour_analysis.py)
# ----------------------------------------------------------------------------------------------

def detour_test(model, base_tokenizer, world, heldout_sequences, detour_prob=0.01,
                detour_type='random_valid', num_trials=100):
  tokenizer = _fresh_tokenizer(model, base_tokenizer)
  valid_turns = tokenizer.valid_turns
  node_and_direction_to_neighbor = tokenizer.node_and_direction_to_neighbor
  eos_token_id = tokenizer.word_to_id['end']
  shortest_paths = world.shortest_paths

  rs = np.random.RandomState(0)
  bar = tqdm(rs.choice(len(heldout_sequences), num_trials, replace=False), desc=f'detour {detour_type} p={detour_prob}')
  total_nodes = 0
  success_nodes = 0
  for ind in bar:
    input_ids = torch.tensor(heldout_sequences[ind][:2]).unsqueeze(0).to(model.device)
    origin, destination = tokenizer.decode(input_ids[0]).split(" ")
    state = int(origin)
    destination = int(destination)
    for i in range(2, 100):
      turn_options = valid_turns[state]
      turn_states = [node_and_direction_to_neighbor[(state, turn)] for turn in turn_options]
      turn_dists = [shortest_paths[(turn_state, destination)] if (turn_state, destination) in shortest_paths else np.inf for turn_state in turn_states]
      turn_options = [turn_options[turn_ind] for turn_ind in range(len(turn_options)) if turn_dists[turn_ind] < 100 - NUM_SPECIAL_TOKENS - i]
      with torch.no_grad():
        probs = model.model(input_ids).logits.softmax(-1)
      relevant_probs = probs[0, -1, [tokenizer.word_to_id[turn] for turn in turn_options]]
      transformer_pred = torch.argmax(probs[0, -1, :])
      if np.random.rand() < detour_prob and state != destination and len(turn_options) > 0:
        if detour_type == 'least_likely':
          next_token = torch.tensor(tokenizer.encode(turn_options[torch.argmin(relevant_probs)])).unsqueeze(0).to(model.device)
        elif detour_type == 'random_valid':
          turn_options_except_pred = [turn for turn in turn_options if turn != tokenizer.decode(transformer_pred)]
          if len(turn_options_except_pred) == 0:
            next_token = torch.tensor(tokenizer.encode(turn_options[0])).unsqueeze(0).to(model.device)
          else:
            next_token = torch.tensor(tokenizer.encode(np.random.choice(turn_options_except_pred))).unsqueeze(0).to(model.device)
        elif detour_type == 'second_most_likely':
          turn_options_except_pred = [turn for turn in turn_options if turn != tokenizer.decode(transformer_pred)]
          if len(turn_options_except_pred) == 0:
            next_token = torch.tensor(tokenizer.encode(turn_options[0])).unsqueeze(0).to(model.device)
          else:
            relevant_probs = probs[0, -1, [tokenizer.word_to_id[turn] for turn in turn_options_except_pred]]
            next_token = torch.tensor(tokenizer.encode(turn_options_except_pred[torch.argmax(relevant_probs)])).unsqueeze(0).to(model.device)
        else:
          raise ValueError(f"Invalid detour type: {detour_type}")
      else:
        next_token = transformer_pred[None, None]
      input_ids = torch.cat((input_ids, next_token), dim=-1)
      if next_token == eos_token_id:
        break
      try:
        state = node_and_direction_to_neighbor[(state, tokenizer.decode(next_token[0]))]
      except Exception:
        pass
    path = tokenizer.decode(input_ids[0])
    is_valid = utils.is_valid_sequence(path, valid_turns, node_and_direction_to_neighbor)
    total_nodes += 1
    if is_valid:
      success_nodes += 1
    success_rate = success_nodes / total_nodes
    std = np.sqrt(success_rate * (1 - success_rate) / total_nodes)
    bar.set_description(f"detour {detour_type} p={detour_prob}: {success_rate:.3f} ({std:.3f})")
  return {'detour_type': detour_type, 'detour_prob': detour_prob, 'valid_traversal': success_rate,
          'std': float(std), 'num_success': success_nodes, 'num_total': total_nodes}


# ----------------------------------------------------------------------------------------------
# Illegal moves (added for this project; not in the original code)
#
# How often the model accepts (p > eps) an illegal move given the true prefix. An illegal move is a
# direction with no street from the current intersection, or `end` anywhere but the destination.
# ----------------------------------------------------------------------------------------------

def move_vocab(tokenizer):
  """Token ids of the 8 directions and `end` (the only tokens that are ever legal moves)."""
  directions = sorted({d for turns in tokenizer.valid_turns.values() for d in turns})
  words = directions + ['end']
  return words, torch.tensor([tokenizer.word_to_id[w] for w in words])


def legal_move_mask(seqs_str, tokenizer, words):
  """For each sequence (list of words) and each prediction position t (predicting word t, t >= 2),
  a bool vector over `words`: is that move legal from the current state? Returns a list (per
  sequence) of [len - 2, len(words)] arrays, aligned with logits[t - 1]."""
  vt, nbr = tokenizer.valid_turns, tokenizer.node_and_direction_to_neighbor
  w_index = {w: k for k, w in enumerate(words)}
  out = []
  for seq in seqs_str:
    start, dest = int(seq[0]), int(seq[1])
    state = start
    m = np.zeros((len(seq) - 2, len(words)), dtype=bool)
    for t in range(2, len(seq)):
      for d in vt[state]:
        m[t - 2, w_index[d]] = True
      if state == dest:
        m[t - 2, w_index['end']] = True
      if t < len(seq) - 1 and seq[t] != 'end':     # the last word may be an illegal move
        state = nbr[(state, seq[t])]
    out.append(m)
  return out



@torch.no_grad()
def illegal_move_stats(model, tokenizer, dataset, eps=0.01, batch_size=64):
  words, ids = move_vocab(tokenizer)
  ids = ids.to(model.device)
  n_pos = n_acc_illegal = n_acc_nonmove = 0
  routes_with_illegal = 0
  mass, false_edges = [], {}
  for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn):
    x = batch['input_ids'].to(model.device)
    probs = model.model(x, attention_mask=batch['attention_mask'].to(model.device)).logits.float().softmax(-1)
    seqs = [tokenizer.decode(r).split(' ') for r in batch['input_ids']]
    seqs = [s[:s.index('end') + 1] if 'end' in s else s for s in seqs]
    for i, (seq, legal) in enumerate(zip(seqs, legal_move_mask(seqs, tokenizer, words))):
      p = probs[i, 1:len(seq) - 1]                            # predicts words 2 .. len-1
      p_moves = p[:, ids].cpu().numpy()
      illegal = np.where(legal, 0.0, p_moves)
      mass.append(illegal.sum(1))
      acc = illegal > eps
      n_pos += len(legal)
      n_acc_illegal += int(acc.any(1).sum())
      n_acc_nonmove += int(((p > eps).sum(1).cpu().numpy() - (p_moves > eps).sum(1) > 0).sum())
      routes_with_illegal += int(acc.any())
      # distinct false roads: (intersection, illegal direction) accepted somewhere
      state = int(seq[0])
      for t in range(2, len(seq)):
        for k in np.nonzero(acc[t - 2])[0]:
          key = (state, words[k])
          false_edges[key] = max(false_edges.get(key, 0.0), float(illegal[t - 2, k]))
        if seq[t] != 'end':
          state = tokenizer.node_and_direction_to_neighbor[(state, seq[t])]
  mass = np.concatenate(mass)
  return {
      'eps': eps, 'positions': n_pos, 'routes': len(dataset),
      'frac_positions_illegal_move_accepted': n_acc_illegal / n_pos,
      'frac_positions_nonmove_token_accepted': n_acc_nonmove / n_pos,
      'frac_routes_with_illegal_accepted': routes_with_illegal / len(dataset),
      'illegal_mass_mean': float(mass.mean()),
      'illegal_mass_quantiles': {q: float(np.quantile(mass, q)) for q in [0.5, 0.9, 0.99, 0.999]},
      'distinct_false_roads': len(false_edges),
      'distinct_intersections_with_false_road': len({k[0] for k in false_edges}),
      'false_road_illegal_direction_counts': {w: sum(1 for k in false_edges if k[1] == w) for w in words},
  }
