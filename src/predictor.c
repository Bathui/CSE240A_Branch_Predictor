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

//------------------------------------//
//        Predictor Functions         //
//------------------------------------//

static uint32_t
gshare_index(uint32_t pc)
{
  // Keep the configured low bits of the original branch address and history.
  return (pc ^ gshare_history) & gshare_history_mask;
}

// Initialize the predictor
//
void
init_predictor()
{
  //
  //TODO: Initialize Branch Predictor Data Structures
  //
  if (bpType != GSHARE) {
    return;
  }

  if (ghistoryBits < 0 || ghistoryBits > 32 ||
      (size_t)ghistoryBits >= sizeof(size_t) * CHAR_BIT) {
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
    case CUSTOM:
    default:
      break;
  }

  // If there is not a compatable bpType then return NOTTAKEN
  return NOTTAKEN;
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
  if (bpType != GSHARE) {
    return;
  }

  uint8_t *counter = &gshare_counters[gshare_index(pc)];
  if (outcome == TAKEN) {
    if (*counter < ST) {
      ++*counter;
    }
  } else if (*counter > SN) {
    --*counter;
  }

  // Train the entry selected by the old history before shifting in the result.
  gshare_history = ((gshare_history << 1) | outcome) & gshare_history_mask;
}
