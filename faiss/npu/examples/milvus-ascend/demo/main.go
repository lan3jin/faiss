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

// 使用 Milvus 现有 tests/go_client/go.mod 中的 v2 Go SDK，本目录不维护独立 go.mod。
// 本地检查只覆盖编译和纯逻辑测试；本轮未连接 Milvus 服务或 Ascend 设备。
package main

import (
	"context"
	cryptorand "crypto/rand"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"math"
	mathrand "math/rand"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/milvus-io/milvus-proto/go-api/v2/commonpb"
	"github.com/milvus-io/milvus/client/v2/column"
	"github.com/milvus-io/milvus/client/v2/entity"
	"github.com/milvus-io/milvus/client/v2/index"
	"github.com/milvus-io/milvus/client/v2/milvusclient"
)

const (
	idField              = "id"
	vectorField          = "embedding"
	minRows              = 10_000
	maxRows              = 1_000_000
	vectorDim            = 64
	topK                 = 10
	requiredTop10Overlap = 0.90
	insertBatch          = 1_024
	maxBatch             = 128
)

type options struct {
	address string
	prefix  string
	rows    int
	batch   int
	warmups int
	repeats int
	timeout time.Duration
	cleanup bool
}

type metricCase struct {
	name  string
	type_ entity.MetricType
}

type rankedHit struct {
	id    int64
	score float32
}

type overlapSummary struct {
	rawMatches                 int
	totalSlots                 int
	minimumBatchAverageOverlap float64
}

type latencySummary struct {
	medianMS float64
	qps      float64
}

func main() {
	opts, err := parseOptions(os.Args[1:])
	if err == nil {
		err = run(opts)
	}
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return
		}
		fmt.Fprintf(os.Stderr, "运行失败：%v\n", err)
		os.Exit(1)
	}
}

func parseOptions(args []string) (options, error) {
	defaultAddress := os.Getenv("MILVUS_ADDR")
	if defaultAddress == "" {
		defaultAddress = "127.0.0.1:19530"
	}
	opts := options{}
	fs := flag.NewFlagSet("milvus-ascend-demo", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	fs.StringVar(&opts.address, "addr", defaultAddress, "Milvus 地址，例如 127.0.0.1:19530")
	fs.StringVar(&opts.prefix, "prefix", "", "集合名前缀；留空时自动生成唯一名称")
	fs.IntVar(&opts.rows, "rows", minRows, "每个集合的行数，范围 10000 到 1000000")
	fs.IntVar(&opts.batch, "batch", 32, "每次搜索的 query 数，范围 1 到 128")
	fs.IntVar(&opts.warmups, "warmups", 1, "每种索引的预热 RPC 次数")
	fs.IntVar(&opts.repeats, "repeats", 5, "每种索引的计时 RPC 次数")
	fs.DurationVar(&opts.timeout, "timeout", 20*time.Minute, "总操作超时")
	fs.BoolVar(&opts.cleanup, "cleanup", false, "成功或失败后仅删除本次创建的集合")
	if err := fs.Parse(args); err != nil {
		return options{}, err
	}
	if fs.NArg() != 0 {
		return options{}, fmt.Errorf("不支持位置参数：%s", strings.Join(fs.Args(), " "))
	}
	if strings.TrimSpace(opts.address) == "" {
		return options{}, fmt.Errorf("-addr 不能为空")
	}
	if opts.rows < minRows || opts.rows > maxRows {
		return options{}, fmt.Errorf("-rows 必须在 %d 到 %d 之间", minRows, maxRows)
	}
	if opts.batch < 1 || opts.batch > maxBatch || opts.batch > opts.rows {
		return options{}, fmt.Errorf("-batch 必须在 1 到 %d 之间且不大于 rows", maxBatch)
	}
	if opts.warmups < 0 {
		return options{}, fmt.Errorf("-warmups 不能小于 0")
	}
	if opts.repeats < 1 {
		return options{}, fmt.Errorf("-repeats 必须大于 0")
	}
	if opts.timeout <= 0 {
		return options{}, fmt.Errorf("-timeout 必须大于 0")
	}
	if opts.prefix != "" {
		if err := validatePrefix(opts.prefix); err != nil {
			return options{}, err
		}
	}
	return opts, nil
}

func validatePrefix(prefix string) error {
	if len(prefix) > 200 || len(prefix) == 0 || prefix[0] < 'a' || prefix[0] > 'z' {
		return fmt.Errorf("-prefix 必须以小写字母开头，且不超过 200 个字符")
	}
	for _, ch := range prefix {
		if (ch < 'a' || ch > 'z') && (ch < '0' || ch > '9') && ch != '_' {
			return fmt.Errorf("-prefix 只允许小写字母、数字和下划线")
		}
	}
	return nil
}

func run(opts options) (retErr error) {
	prefix := opts.prefix
	if prefix == "" {
		var err error
		prefix, err = uniquePrefix()
		if err != nil {
			return fmt.Errorf("生成集合名前缀：%w", err)
		}
	}
	if err := validatePrefix(prefix); err != nil {
		return err
	}

	ctx, cancel := context.WithTimeout(context.Background(), opts.timeout)
	defer cancel()
	client, err := milvusclient.New(ctx, &milvusclient.ClientConfig{Address: opts.address})
	if err != nil {
		return fmt.Errorf("连接 Milvus：%w", err)
	}
	defer func() {
		closeCtx, closeCancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer closeCancel()
		if err := client.Close(closeCtx); err != nil {
			retErr = errors.Join(retErr, fmt.Errorf("关闭 Milvus 客户端：%w", err))
		}
	}()

	serverVersion, err := client.GetServerVersion(ctx, milvusclient.NewGetServerVersionOption())
	if err != nil {
		return fmt.Errorf("读取 Milvus 版本：%w", err)
	}

	metrics := []metricCase{{name: "L2", type_: entity.L2}, {name: "IP", type_: entity.IP}}
	collections := make(map[string]map[string]string, len(metrics))
	allNames := make([]string, 0, len(metrics)*2)
	for _, metric := range metrics {
		cpuName := prefix + "_" + strings.ToLower(metric.name) + "_cpu"
		ascendName := prefix + "_" + strings.ToLower(metric.name) + "_ascend"
		collections[metric.name] = map[string]string{"cpu": cpuName, "ascend": ascendName}
		allNames = append(allNames, cpuName, ascendName)
	}

	fmt.Printf("Milvus 用户端演示：address=%s version=%s rows=%d dim=%d batch=%d topk=%d\n", opts.address, serverVersion, opts.rows, vectorDim, opts.batch, topK)
	fmt.Printf("集合名前缀：%s（已有同名集合时会停止，不会覆盖）\n", prefix)
	fmt.Println("CPU FLAT 与 ASCEND_FLAT 都通过同一 Milvus v2 Go SDK Search RPC 计时；QPS 按 query 向量数计算。")

	for _, name := range allNames {
		exists, err := client.HasCollection(ctx, milvusclient.NewHasCollectionOption(name))
		if err != nil {
			return fmt.Errorf("检查集合 %q：%w", name, err)
		}
		if exists {
			return fmt.Errorf("集合 %q 已存在；请换一个 -prefix。没有修改或删除任何现有数据", name)
		}
	}

	created := make(map[string]struct{}, len(allNames))
	defer func() {
		if !opts.cleanup || len(created) == 0 {
			return
		}
		if err := cleanupCreatedCollections(client, created); err != nil {
			retErr = errors.Join(retErr, err)
		}
	}()

	vectors := makeVectors(opts.rows, vectorDim)
	ids := makeIDs(opts.rows)
	queries := makeQueries(vectors, opts.batch)
	for _, metric := range metrics {
		for _, kind := range []string{"cpu", "ascend"} {
			collectionName := collections[metric.name][kind]
			isAscend := kind == "ascend"
			if err := createCollection(ctx, client, collectionName); err != nil {
				return err
			}
			created[collectionName] = struct{}{}
			indexType := "FLAT"
			if isAscend {
				indexType = "ASCEND_FLAT"
			}
			if err := prepareCollection(ctx, client, collectionName, ids, vectors, metric, indexType); err != nil {
				return err
			}
		}
	}

	for _, metric := range metrics {
		cpuName := collections[metric.name]["cpu"]
		ascendName := collections[metric.name]["ascend"]
		comparison, cpuLatency, ascendLatency, performanceErr := measureSearches(ctx, client, metric, cpuName, ascendName, queries, opts.batch, opts.warmups, opts.repeats, opts.rows)
		if performanceErr != nil {
			observedOverlap := "unavailable"
			if comparison.totalSlots > 0 {
				observedOverlap = fmt.Sprintf("%.6f", comparison.minimumBatchAverageOverlap)
			}
			fmt.Fprintf(os.Stderr, "FAIL metric=%s stage=measurement_or_accuracy batch_queries=%d repeats=%d observed_min_repeat_batch_avg_top10_overlap=%s required=%.6f error=%q\n",
				metric.name, opts.batch, opts.repeats, observedOverlap, requiredTop10Overlap, performanceErr)
			return fmt.Errorf("metric=%s 性能测量：%w", metric.name, performanceErr)
		}
		fmt.Printf("PERF metric=%s cpu_rpc_p50_ms=%.3f cpu_qps=%.1f ascend_rpc_p50_ms=%.3f ascend_qps=%.1f batch_queries=%d repeats=%d all_repeat_top10_overlap=%.6f(%d/%d) min_repeat_batch_avg_top10_overlap=%.6f required=%.6f\n",
			metric.name,
			cpuLatency.medianMS, cpuLatency.qps,
			ascendLatency.medianMS, ascendLatency.qps,
			opts.batch, opts.repeats,
			float64(comparison.rawMatches)/float64(comparison.totalSlots), comparison.rawMatches, comparison.totalSlots,
			comparison.minimumBatchAverageOverlap, requiredTop10Overlap)
	}

	for _, metric := range metrics {
		ascendName := collections[metric.name]["ascend"]
		if err := exerciseCollectionLifecycle(ctx, client, ascendName, metric, opts.rows, opts.batch, queries[0]); err != nil {
			return fmt.Errorf("metric=%s 生命周期演示：%w", metric.name, err)
		}
	}

	if opts.cleanup {
		fmt.Println("cleanup=enabled：程序结束时只删除本轮创建的四个集合")
	} else {
		fmt.Printf("cleanup=disabled：集合保留，prefix=%s\n", prefix)
	}
	fmt.Println("执行边界：索引元数据证明 Milvus 已完成 ASCEND_FLAT 建索引；确认真实 NPU 核函数执行还需检查服务端日志。")
	return nil
}

func uniquePrefix() (string, error) {
	randomBytes := make([]byte, 4)
	if _, err := cryptorand.Read(randomBytes); err != nil {
		return "", err
	}
	return "ascend_flat_demo_" + time.Now().UTC().Format("20060102t150405") + "_" + hex.EncodeToString(randomBytes), nil
}

func createCollection(ctx context.Context, client *milvusclient.Client, collectionName string) error {
	schema := &entity.Schema{
		CollectionName: collectionName,
		Description:    "CPU FLAT and ASCEND_FLAT user demo",
		AutoID:         false,
		Fields: []*entity.Field{
			{Name: idField, DataType: entity.FieldTypeInt64, PrimaryKey: true, AutoID: false},
			{Name: vectorField, DataType: entity.FieldTypeFloatVector, TypeParams: map[string]string{entity.TypeParamDim: fmt.Sprint(vectorDim)}},
		},
	}
	if err := client.CreateCollection(ctx, milvusclient.NewCreateCollectionOption(collectionName, schema).WithShardNum(1)); err != nil {
		return fmt.Errorf("创建集合 %q：%w", collectionName, err)
	}
	return nil
}

func prepareCollection(ctx context.Context, client *milvusclient.Client, collectionName string, ids []int64, vectors [][]float32, metric metricCase, expectedIndexType string) error {
	for start := 0; start < len(ids); start += insertBatch {
		end := start + insertBatch
		if end > len(ids) {
			end = len(ids)
		}
		insertOption := milvusclient.NewColumnBasedInsertOption(
			collectionName,
			column.NewColumnInt64(idField, ids[start:end]),
			column.NewColumnFloatVector(vectorField, vectorDim, vectors[start:end]),
		)
		if _, err := client.Insert(ctx, insertOption); err != nil {
			return fmt.Errorf("插入集合 %q rows=[%d,%d)：%w", collectionName, start, end, err)
		}
	}

	flushTask, err := client.Flush(ctx, milvusclient.NewFlushOption(collectionName))
	if err != nil {
		return fmt.Errorf("flush 集合 %q：%w", collectionName, err)
	}
	if err := flushTask.Await(ctx); err != nil {
		return fmt.Errorf("等待集合 %q flush：%w", collectionName, err)
	}
	sealedSegments, sealedRows, err := verifyFlushedSegments(ctx, client, collectionName, int64(len(ids)))
	if err != nil {
		return err
	}

	idx := index.NewFlatIndex(metric.type_)
	if expectedIndexType == "ASCEND_FLAT" {
		idx = index.NewIndexAscendFlat(metric.type_)
	}
	indexName := collectionName + "_embedding_index"
	indexTask, err := client.CreateIndex(ctx, milvusclient.NewCreateIndexOption(collectionName, vectorField, idx).WithIndexName(indexName))
	if err != nil {
		return fmt.Errorf("为集合 %q 创建 %s 索引：%w", collectionName, expectedIndexType, err)
	}
	if err := indexTask.Await(ctx); err != nil {
		return fmt.Errorf("等待集合 %q 的 %s 索引：%w", collectionName, expectedIndexType, err)
	}
	description, err := client.DescribeIndex(ctx, milvusclient.NewDescribeIndexOption(collectionName, indexName))
	if err != nil {
		return fmt.Errorf("读取集合 %q 索引状态：%w", collectionName, err)
	}
	if description.Index == nil {
		return fmt.Errorf("集合 %q 返回空索引描述", collectionName)
	}
	params := description.Index.Params()
	if actual := params[index.IndexTypeKey]; actual != expectedIndexType {
		return fmt.Errorf("集合 %q index_type=%q，期望 %q", collectionName, actual, expectedIndexType)
	}
	if actual := params[index.MetricTypeKey]; actual != string(metric.type_) {
		return fmt.Errorf("集合 %q metric_type=%q，期望 %q", collectionName, actual, metric.type_)
	}
	if description.State != index.IndexState(commonpb.IndexState_Finished) ||
		description.PendingIndexRows != 0 ||
		description.IndexedRows != int64(len(ids)) ||
		description.TotalRows != int64(len(ids)) {
		return fmt.Errorf("集合 %q 索引未覆盖全部已 flush 行：state=%d pending=%d indexed=%d total=%d expected=%d",
			collectionName, description.State, description.PendingIndexRows, description.IndexedRows, description.TotalRows, len(ids))
	}

	loadTask, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption(collectionName))
	if err != nil {
		return fmt.Errorf("load 集合 %q：%w", collectionName, err)
	}
	if err := loadTask.Await(ctx); err != nil {
		return fmt.Errorf("等待集合 %q load：%w", collectionName, err)
	}
	fmt.Printf("READY metric=%s index=%s collection=%s flushed_segments=%d flushed_rows=%d state=Finished indexed_rows=%d total_rows=%d pending_rows=%d loaded=yes\n",
		metric.name, expectedIndexType, collectionName, sealedSegments, sealedRows,
		description.IndexedRows, description.TotalRows, description.PendingIndexRows)
	return nil
}

func verifyFlushedSegments(ctx context.Context, client *milvusclient.Client, collectionName string, expectedRows int64) (int, int64, error) {
	segments, err := client.GetPersistentSegmentInfo(ctx, milvusclient.NewGetPersistentSegmentInfoOption(collectionName))
	if err != nil {
		return 0, 0, fmt.Errorf("读取集合 %q 持久段状态：%w", collectionName, err)
	}
	if len(segments) == 0 {
		return 0, 0, fmt.Errorf("集合 %q flush 后没有可验证的持久段", collectionName)
	}
	var rows int64
	for _, segment := range segments {
		if segment == nil || !segment.Flushed() {
			if segment == nil {
				return 0, rows, fmt.Errorf("集合 %q 返回空 segment 元数据", collectionName)
			}
			return 0, rows, fmt.Errorf("集合 %q 的 segment %d 状态为 %s，未达到 Flushed", collectionName, segment.ID, segment.State)
		}
		rows += segment.NumRows
	}
	if rows != expectedRows {
		return len(segments), rows, fmt.Errorf("集合 %q 已 flush 段行数=%d，期望=%d", collectionName, rows, expectedRows)
	}
	return len(segments), rows, nil
}

func measureSearches(ctx context.Context, client *milvusclient.Client, metric metricCase, cpuName, ascendName string, queries []entity.Vector, batch, warmups, repeats, rows int) (overlapSummary, latencySummary, latencySummary, error) {
	search := func(collectionName string) ([]milvusclient.ResultSet, float64, error) {
		option := milvusclient.NewSearchOption(collectionName, topK, queries).
			WithANNSField(vectorField).
			WithOutputFields(idField).
			WithConsistencyLevel(entity.ClStrong)
		start := time.Now()
		results, err := client.Search(ctx, option)
		return results, float64(time.Since(start)) / float64(time.Millisecond), err
	}
	for i := 0; i < warmups; i++ {
		for _, collectionName := range orderedCollections(cpuName, ascendName, i) {
			results, _, err := search(collectionName)
			if err != nil {
				return overlapSummary{}, latencySummary{}, latencySummary{}, fmt.Errorf("预热 %s：%w", collectionName, err)
			}
			if err := validateSearchBatch(results, batch, topK, rows, metric.name); err != nil {
				return overlapSummary{}, latencySummary{}, latencySummary{}, fmt.Errorf("预热 %s 结果：%w", collectionName, err)
			}
		}
	}

	summary := overlapSummary{minimumBatchAverageOverlap: 1}
	var accuracyErr error
	cpuSamples := make([]float64, 0, repeats)
	ascendSamples := make([]float64, 0, repeats)
	for i := 0; i < repeats; i++ {
		var cpuResults, ascendResults []milvusclient.ResultSet
		var cpuMS, ascendMS float64
		for _, collectionName := range orderedCollections(cpuName, ascendName, i) {
			results, latencyMS, err := search(collectionName)
			if err != nil {
				return summary, latencySummary{}, latencySummary{}, fmt.Errorf("Search %s：%w", collectionName, err)
			}
			if err := validateSearchBatch(results, batch, topK, rows, metric.name); err != nil {
				return summary, latencySummary{}, latencySummary{}, fmt.Errorf("Search %s 结果：%w", collectionName, err)
			}
			if collectionName == cpuName {
				cpuResults, cpuMS = results, latencyMS
			} else {
				ascendResults, ascendMS = results, latencyMS
			}
		}
		if !validLatency(cpuMS) || !validLatency(ascendMS) {
			return summary, latencySummary{}, latencySummary{}, fmt.Errorf("无效 RPC 延迟 CPU=%.6f ms ASCEND=%.6f ms", cpuMS, ascendMS)
		}
		comparison, err := compareTop10ResultSets(metric.name, batch, rows, cpuResults, ascendResults)
		summary.rawMatches += comparison.rawMatches
		summary.totalSlots += comparison.totalSlots
		if comparison.minimumBatchAverageOverlap < summary.minimumBatchAverageOverlap {
			summary.minimumBatchAverageOverlap = comparison.minimumBatchAverageOverlap
		}
		if err != nil {
			accuracyErr = errors.Join(accuracyErr, fmt.Errorf("repeat=%d：%w", i+1, err))
		}
		cpuSamples = append(cpuSamples, cpuMS)
		ascendSamples = append(ascendSamples, ascendMS)
	}
	if summary.totalSlots == 0 {
		return summary, latencySummary{}, latencySummary{}, errors.Join(accuracyErr, fmt.Errorf("没有可比较的 top10 查询"))
	}
	return summary, summarizeLatency(cpuSamples, batch), summarizeLatency(ascendSamples, batch), accuracyErr
}

func orderedCollections(cpuName, ascendName string, round int) [2]string {
	if round%2 == 1 {
		return [2]string{ascendName, cpuName}
	}
	return [2]string{cpuName, ascendName}
}

func validateSearchBatch(results []milvusclient.ResultSet, batch, expected, rows int, metric string) error {
	if len(results) != batch {
		return fmt.Errorf("query 数=%d，期望=%d", len(results), batch)
	}
	for i, result := range results {
		if _, err := resultHits(result, expected, rows, metric); err != nil {
			return fmt.Errorf("query=%d：%w", i, err)
		}
	}
	return nil
}

func compareTop10ResultSets(metric string, batch, rows int, cpuResults, ascendResults []milvusclient.ResultSet) (overlapSummary, error) {
	if batch <= 0 || rows < topK {
		return overlapSummary{}, fmt.Errorf("batch 和 rows 参数无效：batch=%d rows=%d", batch, rows)
	}
	if len(cpuResults) != batch || len(ascendResults) != batch {
		return overlapSummary{}, fmt.Errorf("Search 返回的 query 数不匹配：CPU=%d ASCEND=%d 期望=%d", len(cpuResults), len(ascendResults), batch)
	}
	cpuIDs := make([][]int64, batch)
	ascendIDs := make([][]int64, batch)
	for query := 0; query < batch; query++ {
		cpuHits, err := resultHits(cpuResults[query], topK, rows, metric)
		if err != nil {
			return overlapSummary{}, fmt.Errorf("query=%d CPU FLAT：%w", query, err)
		}
		ascendHits, err := resultHits(ascendResults[query], topK, rows, metric)
		if err != nil {
			return overlapSummary{}, fmt.Errorf("query=%d ASCEND_FLAT：%w", query, err)
		}
		cpuIDs[query] = hitIDs(cpuHits)
		ascendIDs[query] = hitIDs(ascendHits)
	}
	return evaluateTop10Overlap(cpuIDs, ascendIDs)
}

func resultHits(result milvusclient.ResultSet, expected, rows int, metric string) ([]rankedHit, error) {
	if result.Err != nil {
		return nil, fmt.Errorf("Search result error: %w", result.Err)
	}
	if result.ResultCount != expected || result.IDs == nil || result.IDs.Len() != expected || len(result.Scores) != expected {
		return nil, fmt.Errorf("返回项不完整：result_count=%d ids=%v scores=%d expected=%d", result.ResultCount, result.IDs != nil, len(result.Scores), expected)
	}
	hits := make([]rankedHit, expected)
	seen := make(map[int64]struct{}, expected)
	for i := range hits {
		id, err := result.IDs.GetAsInt64(i)
		if err != nil {
			return nil, fmt.Errorf("读取 rank=%d 的 ID：%w", i, err)
		}
		if id < 0 || id >= int64(rows) {
			return nil, fmt.Errorf("rank=%d 的 ID=%d 超出 [0,%d)", i, id, rows)
		}
		if _, exists := seen[id]; exists {
			return nil, fmt.Errorf("返回重复 ID=%d", id)
		}
		seen[id] = struct{}{}
		hits[i] = rankedHit{id: id, score: result.Scores[i]}
	}
	if err := validateHitOrder(hits, metric); err != nil {
		return nil, err
	}
	return hits, nil
}

func validateHitOrder(hits []rankedHit, metric string) error {
	if metric != "L2" && metric != "IP" {
		return fmt.Errorf("不支持的 metric=%q", metric)
	}
	for i, hit := range hits {
		if math.IsNaN(float64(hit.score)) || math.IsInf(float64(hit.score), 0) {
			return fmt.Errorf("rank=%d 的 score 不是有限值：%v", i, hit.score)
		}
		if i == 0 {
			continue
		}
		previous := hits[i-1].score
		if metric == "L2" && hit.score < previous {
			return fmt.Errorf("L2 返回顺序错误：rank=%d score=%v 小于前一名 %v", i, hit.score, previous)
		}
		if metric == "IP" && hit.score > previous {
			return fmt.Errorf("IP 返回顺序错误：rank=%d score=%v 大于前一名 %v", i, hit.score, previous)
		}
	}
	return nil
}

func evaluateTop10Overlap(cpuIDs, ascendIDs [][]int64) (overlapSummary, error) {
	if len(cpuIDs) == 0 || len(cpuIDs) != len(ascendIDs) {
		return overlapSummary{}, fmt.Errorf("CPU/NPU query 数不匹配或为空：CPU=%d ASCEND=%d", len(cpuIDs), len(ascendIDs))
	}
	var summary overlapSummary
	for query := range cpuIDs {
		if len(cpuIDs[query]) != topK || len(ascendIDs[query]) != topK {
			return overlapSummary{}, fmt.Errorf("query=%d topK 返回项数不匹配：CPU=%d ASCEND=%d expected=%d", query, len(cpuIDs[query]), len(ascendIDs[query]), topK)
		}
		cpuSet, err := uniqueIDSet(cpuIDs[query])
		if err != nil {
			return overlapSummary{}, fmt.Errorf("query=%d CPU FLAT：%w", query, err)
		}
		ascendSet, err := uniqueIDSet(ascendIDs[query])
		if err != nil {
			return overlapSummary{}, fmt.Errorf("query=%d ASCEND_FLAT：%w", query, err)
		}
		for id := range cpuSet {
			if _, exists := ascendSet[id]; exists {
				summary.rawMatches++
			}
		}
		summary.totalSlots += topK
	}
	summary.minimumBatchAverageOverlap = float64(summary.rawMatches) / float64(summary.totalSlots)
	if summary.minimumBatchAverageOverlap < requiredTop10Overlap {
		return summary, fmt.Errorf("batch-average raw top10 overlap=%.6f below required=%.6f (%d/%d)", summary.minimumBatchAverageOverlap, requiredTop10Overlap, summary.rawMatches, summary.totalSlots)
	}
	return summary, nil
}

func uniqueIDSet(ids []int64) (map[int64]struct{}, error) {
	set := make(map[int64]struct{}, len(ids))
	for _, id := range ids {
		if _, exists := set[id]; exists {
			return nil, fmt.Errorf("重复结果 ID=%d", id)
		}
		set[id] = struct{}{}
	}
	return set, nil
}

func hitIDs(hits []rankedHit) []int64 {
	ids := make([]int64, len(hits))
	for i, hit := range hits {
		ids[i] = hit.id
	}
	return ids
}

func summarizeLatency(samples []float64, batch int) latencySummary {
	ordered := append([]float64(nil), samples...)
	sort.Float64s(ordered)
	middle := len(ordered) / 2
	median := ordered[middle]
	if len(ordered)%2 == 0 {
		median = (ordered[middle-1] + ordered[middle]) / 2
	}
	return latencySummary{medianMS: median, qps: float64(batch) * 1_000 / median}
}

func validLatency(value float64) bool {
	return value > 0 && !math.IsNaN(value) && !math.IsInf(value, 0)
}

func exerciseCollectionLifecycle(ctx context.Context, client *milvusclient.Client, collectionName string, metric metricCase, rows, batch int, query entity.Vector) error {
	queryResult, err := client.Query(ctx, milvusclient.NewQueryOption(collectionName).
		WithFilter("id == 1").
		WithOutputFields(idField).
		WithConsistencyLevel(entity.ClStrong))
	if err != nil {
		return fmt.Errorf("Query id == 1：%w", err)
	}
	if queryResult.ResultCount != 1 {
		return fmt.Errorf("Query id == 1 返回 %d 行，期望 1", queryResult.ResultCount)
	}

	filter := fmt.Sprintf("id >= %d", batch)
	filtered, err := client.Search(ctx, milvusclient.NewSearchOption(collectionName, topK, []entity.Vector{query}).
		WithANNSField(vectorField).
		WithFilter(filter).
		WithOutputFields(idField).
		WithConsistencyLevel(entity.ClStrong))
	if err != nil {
		return fmt.Errorf("带过滤条件的 Search：%w", err)
	}
	if len(filtered) != 1 {
		return fmt.Errorf("带过滤条件的 Search 返回 %d 个 query，期望 1", len(filtered))
	}
	hits, err := resultHits(filtered[0], topK, rows, metric.name)
	if err != nil {
		return fmt.Errorf("检查过滤查询结果：%w", err)
	}
	for _, hit := range hits {
		if hit.id < int64(batch) {
			return fmt.Errorf("过滤条件 %q 返回了 id=%d", filter, hit.id)
		}
	}
	fmt.Printf("LIFECYCLE collection=%s query_rows=%d filter=%q filter_hits=%d\n", collectionName, queryResult.ResultCount, filter, len(hits))

	deletedID := int64(rows - 1)
	deleteResult, err := client.Delete(ctx, milvusclient.NewDeleteOption(collectionName).WithInt64IDs(idField, []int64{deletedID}))
	if err != nil {
		return fmt.Errorf("删除 id=%d：%w", deletedID, err)
	}
	if deleteResult.DeleteCount != 1 {
		return fmt.Errorf("DeleteCount=%d，期望 1", deleteResult.DeleteCount)
	}
	flushTask, err := client.Flush(ctx, milvusclient.NewFlushOption(collectionName))
	if err != nil {
		return fmt.Errorf("删除后 flush：%w", err)
	}
	if err := flushTask.Await(ctx); err != nil {
		return fmt.Errorf("等待删除后 flush：%w", err)
	}
	if err := requireNoRow(ctx, client, collectionName, deletedID); err != nil {
		return err
	}

	if err := client.ReleaseCollection(ctx, milvusclient.NewReleaseCollectionOption(collectionName)); err != nil {
		return fmt.Errorf("release 集合：%w", err)
	}
	loadTask, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption(collectionName))
	if err != nil {
		return fmt.Errorf("重新 load 集合：%w", err)
	}
	if err := loadTask.Await(ctx); err != nil {
		return fmt.Errorf("等待重新 load：%w", err)
	}
	if err := requireNoRow(ctx, client, collectionName, deletedID); err != nil {
		return fmt.Errorf("release/load 后复验删除结果：%w", err)
	}

	reloaded, err := client.Search(ctx, milvusclient.NewSearchOption(collectionName, topK, []entity.Vector{query}).
		WithANNSField(vectorField).
		WithFilter(fmt.Sprintf("id < %d", deletedID)).
		WithOutputFields(idField).
		WithConsistencyLevel(entity.ClStrong))
	if err != nil {
		return fmt.Errorf("release/load 后 Search：%w", err)
	}
	if len(reloaded) != 1 {
		return fmt.Errorf("release/load 后 Search 返回 %d 个 query，期望 1", len(reloaded))
	}
	reloadedHits, err := resultHits(reloaded[0], topK, rows, metric.name)
	if err != nil {
		return fmt.Errorf("release/load 后结果检查：%w", err)
	}
	for _, hit := range reloadedHits {
		if hit.id == deletedID {
			return fmt.Errorf("release/load 后仍返回已删除的 id=%d", deletedID)
		}
	}
	fmt.Printf("LIFECYCLE collection=%s delete_id=%d release_reload=ok reloaded_search_hits=%d deleted_row_absent=yes\n", collectionName, deletedID, len(reloadedHits))
	return nil
}

func requireNoRow(ctx context.Context, client *milvusclient.Client, collectionName string, id int64) error {
	result, err := client.Query(ctx, milvusclient.NewQueryOption(collectionName).
		WithFilter(fmt.Sprintf("id == %d", id)).
		WithOutputFields(idField).
		WithConsistencyLevel(entity.ClStrong))
	if err != nil {
		return fmt.Errorf("Query 已删除 id=%d：%w", id, err)
	}
	if result.ResultCount != 0 {
		return fmt.Errorf("已删除 id=%d 仍有 %d 行", id, result.ResultCount)
	}
	return nil
}

func cleanupCreatedCollections(client *milvusclient.Client, created map[string]struct{}) error {
	names := make([]string, 0, len(created))
	for name := range created {
		names = append(names, name)
	}
	sort.Sort(sort.Reverse(sort.StringSlice(names)))
	var cleanupErr error
	for _, name := range names {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		exists, err := client.HasCollection(ctx, milvusclient.NewHasCollectionOption(name))
		if err != nil {
			cleanupErr = errors.Join(cleanupErr, fmt.Errorf("cleanup 检查集合 %q：%w", name, err))
			cancel()
			continue
		}
		if !exists {
			fmt.Printf("cleanup=already_absent collection=%s\n", name)
			cancel()
			continue
		}
		releaseErr := client.ReleaseCollection(ctx, milvusclient.NewReleaseCollectionOption(name))
		dropErr := client.DropCollection(ctx, milvusclient.NewDropCollectionOption(name))
		if dropErr != nil {
			cleanupErr = errors.Join(cleanupErr, fmt.Errorf("cleanup 删除集合 %q（release error=%v）：%w", name, releaseErr, dropErr))
		} else {
			fmt.Printf("cleanup=removed collection=%s\n", name)
		}
		cancel()
	}
	return cleanupErr
}

func makeIDs(rows int) []int64 {
	ids := make([]int64, rows)
	for i := range ids {
		ids[i] = int64(i)
	}
	return ids
}

func makeVectors(rows, dim int) [][]float32 {
	vectors := make([][]float32, rows)
	for row := range vectors {
		rng := mathrand.New(mathrand.NewSource(20261101 + int64(row)*7919))
		vector := make([]float32, dim)
		var normSquared float64
		for col := range vector {
			value := rng.Float32()*2 - 1
			vector[col] = value
			normSquared += float64(value * value)
		}
		norm := float32(math.Sqrt(normSquared))
		for col := range vector {
			vector[col] /= norm
		}
		vectors[row] = vector
	}
	return vectors
}

func makeQueries(vectors [][]float32, batch int) []entity.Vector {
	queries := make([]entity.Vector, batch)
	for i := range queries {
		queries[i] = entity.FloatVector(vectors[i])
	}
	return queries
}
