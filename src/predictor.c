//========================================================//
//  predictor.c                                           //
//  Source file for the Branch Predictor                  //
//                                                        //
//  Implement the various branch predictors below as      //
//  described in the README                               //
//========================================================//
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include "predictor.h"

//
// TODO:Student Information
//
const char *studentName = "NAME";
const char *studentID   = "PID";
const char *email       = "EMAIL";

//------------------------------------//
//      Predictor Configuration       //
//------------------------------------//

// Handy Global for use in output routines
const char *bpName[4] = { "Static", "Gshare",
                          "Tournament", "Custom" };

int ghistoryBits; // Number of bits used for Global History
int lhistoryBits; // Number of bits used for Local History
int pcIndexBits;  // Number of bits used for PC index
int bpType;       // Branch Prediction Type
int verbose;

//------------------------------------//
//      Predictor Data Structures     //
//------------------------------------//

//
//TODO: Add your own Branch Predictor data structures here
//

// Gshare stores one 2-bit counter state per byte.
static uint32_t gshare_history;
static uint32_t gshare_history_mask;
static uint8_t *gshare_counters;

// The global history indexes both the global prediction and chooser tables.
static uint32_t tournament_global_history;
static uint32_t tournament_global_mask;
static uint8_t *tournament_global_counters;
static uint8_t *tournament_chooser;

// Each PC index stores a history that indexes the local prediction table.
static uint32_t tournament_pc_mask;
static uint32_t tournament_local_mask;
static uint32_t *tournament_local_histories;
static uint8_t *tournament_local_counters;

// Chooser states 0 and 1 select local, while 2 and 3 select global.
enum { WEAK_GLOBAL = 2 };

// Custom combines TAGE, a local predictor, and a tagged statistical corrector.
// Logical hardware state: 64,791 bits out of 65,792.
// TAGE base: 2048 x 2 = 4096 bits.
// TAGE tagged: 512 x 12 + 512 x 13 + 512 x 13 + 512 x 14 + 512 x 14 + 256 x 15 = 37632 bits.
// Each tagged entry stores a tag, a 3-bit direction counter, and 2 usefulness bits.
// Tag zero denotes an empty TAGE entry.
// TAGE history and alternate selector: 128 + 4 bits.
// Local histories and chooser: 512 x (8 + 2) bits.
// Local direction counters: 256 x 2 bits. Local total: 5632 bits.
// Corrector: 32 x (12 tag + 5 retention + 5 x (8 + 32 + 32 + 32) weights)
// = 17184 bits. Retention zero denotes an empty corrector entry.
// Periodic path state: 4 x (16 PC bits + 7 count bits) = 92 bits.
// Phase state: three 7-bit balances and a 2-bit not-taken streak = 23 bits.
enum {
  TAGE_TABLE_COUNT = 6,
  TAGE_BASE_INDEX_BITS = 11,
  TAGE_BASE_ENTRIES = 1 << TAGE_BASE_INDEX_BITS,
  TAGE_TAGGED_ENTRIES = 2816,
  CUSTOM_LOCAL_PC_BITS = 9,
  CUSTOM_LOCAL_HISTORY_BITS = 8,
  CUSTOM_LOCAL_PC_ENTRIES = 1 << CUSTOM_LOCAL_PC_BITS,
  CUSTOM_LOCAL_PATTERNS = 1 << CUSTOM_LOCAL_HISTORY_BITS,
  WEAK_TAGE = 2,
  CORRECTOR_ENTRIES = 32,
  CORRECTOR_WAYS = 4,
  CORRECTOR_TAG_BITS = 12,
  CORRECTOR_REWARD_LIMIT = 31,
  CORRECTOR_COUNTER_MIN = -16,
  CORRECTOR_COUNTER_MAX = 15,
  CORRECTOR_MARGIN = 10,
  PATH_PERIOD_COUNT = 4,
  PATH_PC_BITS = 16,
  PATH_REPEAT_LIMIT = 123,
  PHASE_BOUND = 63
};

struct tage_entry {
  uint16_t tag;
  int8_t counter;
  uint8_t useful;
};

static const unsigned tage_history_lengths[TAGE_TABLE_COUNT] = {4, 7, 12, 21, 36, 128};
static const unsigned tage_index_widths[TAGE_TABLE_COUNT] = {9, 9, 9, 9, 9, 8};
static const unsigned tage_tag_widths[TAGE_TABLE_COUNT] = {7, 8, 8, 9, 9, 10};
static struct tage_entry tage_tables[TAGE_TAGGED_ENTRIES];
static uint8_t tage_base[TAGE_BASE_ENTRIES];
static uint64_t tage_history_low;
static uint64_t tage_history_high;
static int8_t tage_use_alternate;

static uint16_t custom_local_histories[CUSTOM_LOCAL_PC_ENTRIES];
static uint8_t custom_local_counters[CUSTOM_LOCAL_PATTERNS];
static uint8_t custom_chooser[CUSTOM_LOCAL_PC_ENTRIES];

struct corrector_entry {
  uint16_t tag;
  uint8_t retention;
  int8_t global_weights[8];
  int8_t local_weights[32];
  int8_t phase_weights[32];
  int8_t period_weights[32];
};

static struct corrector_entry corrector[CORRECTOR_ENTRIES];
static uint16_t path_pcs[PATH_PERIOD_COUNT];
static uint8_t path_repeats[PATH_PERIOD_COUNT];
static int8_t phase_balance[3];
static uint8_t not_taken_streak;

// A lookup describes one prediction and is recomputed from the old history at training.
struct tage_lookup {
  struct tage_entry *slots[TAGE_TABLE_COUNT];
  uint16_t tags[TAGE_TABLE_COUNT];
  uint8_t *base_counter;
  int provider;
  int alternate;
  int weak_provider;
  uint8_t provider_prediction;
  uint8_t alternate_prediction;
  uint8_t prediction;
};

//------------------------------------//
//        Predictor Functions         //
//------------------------------------//

static uint32_t
gshare_index(uint32_t pc)
{
  // Keep the configured low bits of the original branch address and history.
  return (pc ^ gshare_history) & gshare_history_mask;
}

static int
valid_index_bits(int bits)
{
  return bits >= 0 && bits <= 32 && (size_t)bits < sizeof(size_t) * CHAR_BIT;
}

static void
init_gshare(void)
{
  if (!valid_index_bits(ghistoryBits)) {
    fprintf(stderr, "Invalid Gshare history length: %d\n", ghistoryBits);
    exit(EXIT_FAILURE);
  }

  size_t table_entries = (size_t)1 << ghistoryBits;
  free(gshare_counters);
  gshare_counters = malloc(table_entries);
  if (gshare_counters == NULL) {
    fprintf(stderr, "Could not allocate the Gshare counter table\n");
    exit(EXIT_FAILURE);
  }

  memset(gshare_counters, WN, table_entries);
  gshare_history = 0;
  gshare_history_mask = (uint32_t)(table_entries - 1);
}

static void
init_tournament(int global_bits, int local_bits, int pc_bits)
{
  if (!valid_index_bits(global_bits) || !valid_index_bits(local_bits) ||
      !valid_index_bits(pc_bits)) {
    fprintf(stderr, "Invalid Tournament configuration: %d:%d:%d\n",
            global_bits, local_bits, pc_bits);
    exit(EXIT_FAILURE);
  }

  size_t global_entries = (size_t)1 << global_bits;
  size_t local_entries = (size_t)1 << local_bits;
  size_t pc_entries = (size_t)1 << pc_bits;

  free(tournament_global_counters);
  free(tournament_chooser);
  free(tournament_local_histories);
  free(tournament_local_counters);
  tournament_global_counters = malloc(global_entries);
  tournament_chooser = malloc(global_entries);
  tournament_local_histories = calloc(pc_entries, sizeof(*tournament_local_histories));
  tournament_local_counters = malloc(local_entries);
  if (!tournament_global_counters || !tournament_chooser ||
      !tournament_local_histories || !tournament_local_counters) {
    fprintf(stderr, "Could not allocate the Tournament tables\n");
    exit(EXIT_FAILURE);
  }

  memset(tournament_global_counters, WN, global_entries);
  memset(tournament_chooser, WEAK_GLOBAL, global_entries);
  memset(tournament_local_counters, WN, local_entries);
  tournament_global_history = 0;
  tournament_global_mask = (uint32_t)(global_entries - 1);
  tournament_local_mask = (uint32_t)(local_entries - 1);
  tournament_pc_mask = (uint32_t)(pc_entries - 1);
}

static void
init_custom(void)
{
  memset(tage_tables, 0, sizeof(tage_tables));
  memset(tage_base, WN, sizeof(tage_base));
  memset(custom_local_histories, 0, sizeof(custom_local_histories));
  memset(custom_local_counters, WN, sizeof(custom_local_counters));
  memset(custom_chooser, WEAK_TAGE, sizeof(custom_chooser));
  tage_history_low = 0;
  tage_history_high = 0;
  tage_use_alternate = 0;
  memset(corrector, 0, sizeof(corrector));
  memset(path_pcs, 0, sizeof(path_pcs));
  memset(path_repeats, 0, sizeof(path_repeats));
  memset(phase_balance, 0, sizeof(phase_balance));
  not_taken_streak = 0;
}

// Initialize the predictor
//
void
init_predictor()
{
  //
  //TODO: Initialize Branch Predictor Data Structures
  //
  switch (bpType) {
    case GSHARE:
      init_gshare();
      break;
    case TOURNAMENT:
      init_tournament(ghistoryBits, lhistoryBits, pcIndexBits);
      break;
    case CUSTOM:
      init_custom();
      break;
  }
}

static uint8_t
tournament_prediction(uint32_t pc)
{
  if (tournament_chooser[tournament_global_history] >= WEAK_GLOBAL) {
    return tournament_global_counters[tournament_global_history] >= WT;
  }
  uint32_t local_history = tournament_local_histories[pc & tournament_pc_mask];
  return tournament_local_counters[local_history] >= WT;
}

static unsigned
fold_history_word(uint64_t history, unsigned width)
{
  // The supported widths have at most 11 chunks per 64-bit word.
  if (width < 8) history ^= history >> (8 * width);
  history ^= history >> (4 * width);
  history ^= history >> (2 * width);
  history ^= history >> width;
  return (unsigned)history & ((1u << width) - 1);
}

static unsigned
fold_history(uint64_t low, uint64_t high, unsigned width)
{
  unsigned folded = fold_history_word(low, width);
  if (high) {
    // Align the older word's low bit with bit 64 of the full history.
    unsigned offset = 64 % width;
    unsigned older = fold_history_word(high, width);
    folded ^= ((older << offset) | (older >> (width - offset))) & ((1u << width) - 1);
  }
  return folded;
}

static void
lookup_tage(uint32_t pc, struct tage_lookup *lookup)
{
  lookup->provider = -1;
  lookup->alternate = -1;
  unsigned base_index = (pc ^ (pc >> TAGE_BASE_INDEX_BITS)) & (TAGE_BASE_ENTRIES - 1);
  lookup->base_counter = &tage_base[base_index];

  unsigned table_offset = 0;
  // Search shortest to longest so the last two matches are the provider and alternate.
  for (int table = 0; table < TAGE_TABLE_COUNT; ++table) {
    unsigned length = tage_history_lengths[table];
    uint64_t low = tage_history_low;
    uint64_t high = length > 64 ? tage_history_high : 0;
    if (length < 64) low &= (UINT64_C(1) << length) - 1;
    if (length > 64 && length < 128) high &= (UINT64_C(1) << (length - 64)) - 1;

    unsigned tag_width = tage_tag_widths[table];
    unsigned index_width = tage_index_widths[table];
    unsigned table_entries = 1u << index_width;
    unsigned folded_index = length <= index_width
        ? (unsigned)low : fold_history(low, high, index_width);
    unsigned folded_tag = length <= tag_width ? (unsigned)low
        : tag_width == index_width ? folded_index : fold_history(low, high, tag_width);
    unsigned folded_tag_short = length < tag_width
        ? (unsigned)low : fold_history(low, high, tag_width - 1);
    unsigned index = (pc ^ (pc >> (table + 3)) ^ folded_index) & (table_entries - 1);
    uint16_t tag = (pc ^ (pc >> (tag_width + 1)) ^ folded_tag ^ (folded_tag_short << 1)) &
                   ((1u << tag_width) - 1);
    struct tage_entry *entry = &tage_tables[table_offset + index];
    table_offset += table_entries;
    lookup->slots[table] = entry;
    lookup->tags[table] = tag ? tag : 1;
    if (entry->tag == lookup->tags[table]) {
      lookup->alternate = lookup->provider;
      lookup->provider = table;
    }
  }

  uint8_t base_prediction = *lookup->base_counter >= WT;
  lookup->alternate_prediction = lookup->alternate >= 0
      ? lookup->slots[lookup->alternate]->counter >= 0 : base_prediction;
  lookup->weak_provider = 0;
  lookup->provider_prediction = base_prediction;
  lookup->prediction = base_prediction;
  if (lookup->provider >= 0) {
    const struct tage_entry *entry = lookup->slots[lookup->provider];
    lookup->provider_prediction = entry->counter >= 0;
    lookup->weak_provider = entry->counter == -1 || entry->counter == 0;
    // A weak provider without useful history can defer to the alternate.
    lookup->prediction = lookup->weak_provider && entry->useful == 0 && tage_use_alternate >= 0
        ? lookup->alternate_prediction : lookup->provider_prediction;
  }
}

static unsigned
custom_local_index(uint32_t pc)
{
  return (pc ^ (pc >> CUSTOM_LOCAL_PC_BITS)) & (CUSTOM_LOCAL_PC_ENTRIES - 1);
}

static uint8_t
custom_base_prediction(unsigned local_index, uint8_t tage_prediction)
{
  if (custom_chooser[local_index] < WEAK_TAGE) {
    return custom_local_counters[custom_local_histories[local_index]] >= WT;
  }
  return tage_prediction;
}

static unsigned
corrector_set(uint32_t pc)
{
  uint32_t hash = (pc ^ (pc >> 16)) * 0x7feb352du;
  hash ^= (hash >> 15) ^ (hash >> 25);
  return (hash & ((CORRECTOR_ENTRIES / CORRECTOR_WAYS) - 1)) * CORRECTOR_WAYS;
}

static struct corrector_entry *
lookup_corrector(uint32_t pc, int allocate)
{
  unsigned set = corrector_set(pc);
  unsigned tag = (pc ^ (pc >> (CORRECTOR_TAG_BITS + 1))) &
                 ((1u << CORRECTOR_TAG_BITS) - 1);
  struct corrector_entry *victim = &corrector[set];
  for (unsigned way = 0; way < CORRECTOR_WAYS; ++way) {
    struct corrector_entry *entry = &corrector[set + way];
    if (entry->retention && entry->tag == tag) return entry;
    if (entry->retention < victim->retention) victim = entry;
  }
  if (!allocate) return NULL;
  if (victim->retention > 1) {
    --victim->retention;
    return NULL;
  }
  *victim = (struct corrector_entry){.tag = tag, .retention = 3};
  return victim;
}

static unsigned
path_key(uint32_t pc)
{
  return (pc ^ (pc >> 10)) & ((1u << PATH_PC_BITS) - 1);
}

static unsigned
period_position(uint32_t pc)
{
  unsigned key = path_key(pc);
  for (unsigned lag = 0; lag < PATH_PERIOD_COUNT; ++lag) {
    if (path_pcs[lag] == key) return (path_repeats[lag] + 1) / (lag + 1);
  }
  return 0;
}

struct corrector_lookup {
  int8_t *global;
  int8_t *local;
  int8_t *phase;
  int8_t *period;
  int score;
};

static struct corrector_lookup
score_corrector(struct corrector_entry *entry, uint32_t pc, unsigned local_history,
                const struct tage_lookup *tage, uint8_t base)
{
  unsigned phase = (unsigned)(phase_balance[0] + phase_balance[1] + phase_balance[2]);
  unsigned position = period_position(pc);

  struct corrector_lookup lookup = {
    .global = &entry->global_weights[(unsigned)tage_history_low & 7u],
    // Combine the shortest local pattern with a coarse phase bucket.
    .local = &entry->local_weights[(local_history & 7u) | ((phase & 12u) << 1)],
    .phase = &entry->phase_weights[phase & 31u],
    .period = &entry->period_weights[position & 31u]
  };
  int counter = tage->provider < 0
      ? (int)*tage->base_counter - WT : tage->slots[tage->provider]->counter;
  int strength = counter >= 0 ? counter : -counter - 1;
  int baseline_weight = 4 + strength;

  // The odd baseline vote breaks ties in favor of TAGE + local.
  int score = *lookup.global + *lookup.local + *lookup.phase + *lookup.period;
  lookup.score = 2 * score + (base == TAKEN ? 2 * baseline_weight + 1
                                             : -2 * baseline_weight - 1);
  return lookup;
}

static uint8_t
custom_prediction(uint32_t pc)
{
  unsigned index = custom_local_index(pc);
  struct corrector_entry *entry = lookup_corrector(pc, 0);
  if (!entry && custom_chooser[index] < WEAK_TAGE) {
    return custom_local_counters[custom_local_histories[index]] >= WT;
  }

  struct tage_lookup lookup;
  lookup_tage(pc, &lookup);
  uint8_t base = custom_base_prediction(index, lookup.prediction);
  if (!entry) return base;
  return score_corrector(entry, pc, custom_local_histories[index], &lookup, base).score >= 0;
}

// Make a prediction for conditional branch instruction at PC 'pc'
// Returning TAKEN indicates a prediction of taken; returning NOTTAKEN
// indicates a prediction of not taken
//
uint8_t
make_prediction(uint32_t pc)
{
  //
  //TODO: Implement prediction scheme
  //

  // Make a prediction based on the bpType
  switch (bpType) {
    case STATIC:
      return TAKEN;
    case GSHARE:
      return gshare_counters[gshare_index(pc)] >= WT ? TAKEN : NOTTAKEN;
    case TOURNAMENT:
      return tournament_prediction(pc);
    case CUSTOM:
      return custom_prediction(pc);
    default:
      break;
  }

  // If there is not a compatable bpType then return NOTTAKEN
  return NOTTAKEN;
}

static void
update_counter(uint8_t *counter, int increase)
{
  if (increase) {
    if (*counter < ST) {
      ++*counter;
    }
  } else if (*counter > SN) {
    --*counter;
  }
}

static void
train_gshare(uint32_t pc, uint8_t outcome)
{
  update_counter(&gshare_counters[gshare_index(pc)], outcome == TAKEN);

  // Train the entry selected by the old history before shifting in the result.
  gshare_history = ((gshare_history << 1) | outcome) & gshare_history_mask;
}

static void
train_tournament(uint32_t pc, uint8_t outcome)
{
  uint32_t *local_history = &tournament_local_histories[pc & tournament_pc_mask];
  uint8_t *local_counter = &tournament_local_counters[*local_history];
  uint8_t *global_counter = &tournament_global_counters[tournament_global_history];
  uint8_t local_prediction = *local_counter >= WT;
  uint8_t global_prediction = *global_counter >= WT;

  // Use the original predictions to reward the correct side only on disagreement.
  if (local_prediction != global_prediction) {
    update_counter(&tournament_chooser[tournament_global_history],
                   global_prediction == outcome);
  }

  // Train both components before updating the histories that selected them.
  update_counter(local_counter, outcome == TAKEN);
  update_counter(global_counter, outcome == TAKEN);
  *local_history = ((*local_history << 1) | outcome) & tournament_local_mask;
  tournament_global_history =
      ((tournament_global_history << 1) | outcome) & tournament_global_mask;
}

static int
saturate(int value, int delta, int minimum, int maximum)
{
  value += delta;
  if (value < minimum) {
    return minimum;
  }
  if (value > maximum) {
    return maximum;
  }
  return value;
}

static void
allocate_tage_entry(const struct tage_lookup *lookup, uint8_t outcome)
{
  // Try up to two longer histories, skipping the table immediately after a new entry.
  int remaining = 2;
  for (int table = lookup->provider + 1; table < TAGE_TABLE_COUNT; ++table) {
    struct tage_entry *entry = lookup->slots[table];
    if (entry->useful == 0) {
      *entry = (struct tage_entry){
        .tag = lookup->tags[table],
        .counter = outcome == TAKEN ? 0 : -1,
        .useful = 0
      };
      if (--remaining == 0) return;
      ++table;
    }
  }

  if (remaining != 2) return;
  // Reduce protection only in the candidate slots when no allocation succeeds.
  for (int table = lookup->provider + 1; table < TAGE_TABLE_COUNT; ++table) {
    --lookup->slots[table]->useful;
  }
}

static void
train_tage(const struct tage_lookup *lookup, uint8_t outcome)
{
  struct tage_entry *provider = lookup->provider >= 0 ? lookup->slots[lookup->provider] : NULL;
  int delta = outcome == TAKEN ? 1 : -1;
  if (!provider || provider->useful == 0) {
    if (lookup->alternate >= 0) {
      struct tage_entry *alternate = lookup->slots[lookup->alternate];
      alternate->counter = saturate(alternate->counter, delta, -4, 3);
    } else {
      update_counter(lookup->base_counter, outcome == TAKEN);
    }
  }

  if (provider) {
    if (lookup->provider_prediction != lookup->alternate_prediction) {
      if (lookup->weak_provider && provider->useful == 0) {
        int reward = lookup->alternate_prediction == outcome ? 1 : -1;
        tage_use_alternate = saturate(tage_use_alternate, reward, -8, 7);
      }
      int reward = lookup->provider_prediction == outcome ? 1 : -1;
      provider->useful = saturate(provider->useful, reward, 0, 3);
    }
    provider->counter = saturate(provider->counter, delta, -4, 3);
  }

  if (lookup->prediction != outcome && lookup->provider_prediction != outcome) {
    allocate_tage_entry(lookup, outcome);
  }

  tage_history_high = (tage_history_high << 1) | (tage_history_low >> 63);
  tage_history_low = (tage_history_low << 1) | outcome;
}

static void
train_corrector(uint32_t pc, unsigned local_history, const struct tage_lookup *tage,
                uint8_t base, uint8_t outcome)
{
  // A baseline miss is evidence that the branch can benefit from a corrector entry.
  struct corrector_entry *entry = lookup_corrector(pc, base != outcome);
  if (!entry) return;

  struct corrector_lookup lookup = score_corrector(entry, pc, local_history, tage, base);
  if (base != outcome && entry->retention < CORRECTOR_REWARD_LIMIT) {
    ++entry->retention;
  }
  if ((lookup.score >= 0) != outcome ||
      (lookup.score >= -2 * CORRECTOR_MARGIN && lookup.score <= 2 * CORRECTOR_MARGIN)) {
    int delta = outcome == TAKEN ? 1 : -1;
    *lookup.global = saturate(*lookup.global, delta, CORRECTOR_COUNTER_MIN, CORRECTOR_COUNTER_MAX);
    *lookup.local = saturate(*lookup.local, delta, CORRECTOR_COUNTER_MIN, CORRECTOR_COUNTER_MAX);
    *lookup.phase = saturate(*lookup.phase, delta, CORRECTOR_COUNTER_MIN, CORRECTOR_COUNTER_MAX);
    *lookup.period = saturate(*lookup.period, delta, CORRECTOR_COUNTER_MIN, CORRECTOR_COUNTER_MAX);
  }
}

static void
update_corrector_history(uint32_t pc, uint8_t outcome)
{
  unsigned key = path_key(pc);
  // Count consecutive matches at each lag so this also detects multi-branch loops.
  for (int lag = PATH_PERIOD_COUNT - 1; lag >= 0; --lag) {
    if (path_pcs[lag] == key) {
      if (path_repeats[lag] < PATH_REPEAT_LIMIT) ++path_repeats[lag];
    } else {
      path_repeats[lag] = 0;
    }
    path_pcs[lag] = lag ? path_pcs[lag - 1] : key;
  }

  // Two not-taken branches mark a phase boundary. Balances preserve progress
  // through neighboring phases even if individual loop trip counts change.
  if (outcome == TAKEN) {
    not_taken_streak = 0;
  } else if (not_taken_streak <= 2) {
    ++not_taken_streak;
  }
  if (not_taken_streak == 2) {
    phase_balance[2] = phase_balance[1];
    phase_balance[1] = phase_balance[0];
    phase_balance[0] = 0;
  } else {
    phase_balance[0] = saturate(phase_balance[0], outcome == TAKEN ? 1 : -1,
                                -PHASE_BOUND, PHASE_BOUND);
  }
}

static void
train_custom(uint32_t pc, uint8_t outcome)
{
  struct tage_lookup lookup;
  lookup_tage(pc, &lookup);
  unsigned index = custom_local_index(pc);
  uint16_t *history = &custom_local_histories[index];
  uint8_t *counter = &custom_local_counters[*history];
  uint8_t local_prediction = *counter >= WT;

  uint8_t base = custom_chooser[index] < WEAK_TAGE ? local_prediction : lookup.prediction;
  train_corrector(pc, *history, &lookup, base, outcome);
  update_corrector_history(pc, outcome);

  // Pick a side per PC and train both components even when the chooser selects local.
  if (local_prediction != lookup.prediction) {
    update_counter(&custom_chooser[index], lookup.prediction == outcome);
  }
  update_counter(counter, outcome == TAKEN);
  *history = ((*history << 1) | outcome) & (CUSTOM_LOCAL_PATTERNS - 1);
  train_tage(&lookup, outcome);
}

// Train the predictor the last executed branch at PC 'pc' and with
// outcome 'outcome' (true indicates that the branch was taken, false
// indicates that the branch was not taken)
//
void
train_predictor(uint32_t pc, uint8_t outcome)
{
  //
  //TODO: Implement Predictor training
  //
  switch (bpType) {
    case GSHARE:
      train_gshare(pc, outcome);
      break;
    case TOURNAMENT:
      train_tournament(pc, outcome);
      break;
    case CUSTOM:
      train_custom(pc, outcome);
      break;
  }
}
