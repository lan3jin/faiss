/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * All rights reserved.
 *
 * Licensed under the MIT License (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://opensource.org/license/mit
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package main

import (
	"math"
	"reflect"
	"strings"
	"testing"
)

func makeIDsFrom(count int, start int64) []int64 {
	ids := make([]int64, count)
	for i := range ids {
		ids[i] = start + int64(i)
	}
	return ids
}

func TestTop10OverlapAcceptsExactlyNinetyPercent(t *testing.T) {
	cpu := [][]int64{makeIDs(topK)}
	ascend := [][]int64{append(makeIDs(topK-1), 99)}
	summary, err := evaluateTop10Overlap(cpu, ascend)
	if err != nil {
		t.Fatalf("evaluate 9/10 overlap: %v", err)
	}
	if summary.rawMatches != 9 || summary.totalSlots != 10 || summary.minimumBatchAverageOverlap != requiredTop10Overlap {
		t.Fatalf("summary=%+v, want 9/10 at threshold %.6f", summary, requiredTop10Overlap)
	}
}

func TestTop10OverlapRejectsCompletelyWrongSyntheticResults(t *testing.T) {
	cpu := [][]int64{makeIDs(topK)}
	ascend := [][]int64{makeIDsFrom(topK, 100)}
	summary, err := evaluateTop10Overlap(cpu, ascend)
	if err == nil {
		t.Fatal("evaluateTop10Overlap accepted a completely different top10")
	}
	if summary.rawMatches != 0 || summary.totalSlots != 10 || summary.minimumBatchAverageOverlap != 0 {
		t.Fatalf("failure summary=%+v, want 0/10", summary)
	}
	if !strings.Contains(err.Error(), "required=0.900000") {
		t.Fatalf("error=%q, want the fixed required threshold", err)
	}
}

func TestTop10OverlapRejectsBelowThreshold(t *testing.T) {
	cpu := [][]int64{makeIDs(topK)}
	ascend := [][]int64{append(makeIDs(topK-2), 100, 101)}
	summary, err := evaluateTop10Overlap(cpu, ascend)
	if err == nil {
		t.Fatal("evaluateTop10Overlap accepted a result below the fixed threshold")
	}
	if summary.rawMatches != 8 || summary.totalSlots != 10 || summary.minimumBatchAverageOverlap != 0.8 {
		t.Fatalf("summary=%+v, want raw overlap 8/10", summary)
	}
}

func TestTop10OverlapUsesAverageAcrossAllQueriesInBatch(t *testing.T) {
	cpu := [][]int64{makeIDs(topK), makeIDs(topK)}
	ascend := [][]int64{makeIDs(topK), append(makeIDs(topK-2), 100, 101)}
	summary, err := evaluateTop10Overlap(cpu, ascend)
	if err != nil {
		t.Fatalf("evaluate batch average of 10/10 and 8/10: %v", err)
	}
	if summary.rawMatches != 18 || summary.totalSlots != 20 || summary.minimumBatchAverageOverlap != requiredTop10Overlap {
		t.Fatalf("summary=%+v, want batch average 18/20", summary)
	}
}

func TestReturnedScoreOrderMatchesMetric(t *testing.T) {
	tests := []struct {
		name    string
		metric  string
		hits    []rankedHit
		wantErr bool
	}{
		{name: "L2 ascending", metric: "L2", hits: []rankedHit{{id: 1, score: 1}, {id: 2, score: 2}}},
		{name: "L2 reversed", metric: "L2", hits: []rankedHit{{id: 1, score: 2}, {id: 2, score: 1}}, wantErr: true},
		{name: "IP descending", metric: "IP", hits: []rankedHit{{id: 1, score: 2}, {id: 2, score: 1}}},
		{name: "IP reversed", metric: "IP", hits: []rankedHit{{id: 1, score: 1}, {id: 2, score: 2}}, wantErr: true},
		{name: "non-finite", metric: "L2", hits: []rankedHit{{id: 1, score: float32(math.NaN())}}, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validateHitOrder(tt.hits, tt.metric)
			if (err != nil) != tt.wantErr {
				t.Fatalf("validateHitOrder() error=%v, wantErr=%v", err, tt.wantErr)
			}
		})
	}
}

func TestFixtureIsDeterministicAndUnitLength(t *testing.T) {
	left := makeVectors(32, vectorDim)
	right := makeVectors(32, vectorDim)
	if !reflect.DeepEqual(left, right) {
		t.Fatal("fixture changed between identical calls")
	}
	if reflect.DeepEqual(left[0], left[1]) {
		t.Fatal("fixture generated duplicate first rows")
	}
	for row, vector := range left {
		var normSquared float64
		for col, value := range vector {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) || value < -1 || value > 1 {
				t.Fatalf("row=%d col=%d has unsafe value %v", row, col, value)
			}
			normSquared += float64(value * value)
		}
		if math.Abs(normSquared-1) > 1e-5 {
			t.Fatalf("row=%d squared norm=%f, want approximately 1", row, normSquared)
		}
	}
}
