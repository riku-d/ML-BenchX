/**
 * The API contract, and the only place the app talks to the server.
 *
 * Types here mirror the Pydantic models in `backend/app/schemas.py` and the
 * dictionaries `backend/app/workspace.py` returns. They are written by hand rather
 * than generated, so the rule is: if a field is added on the server and not here, the
 * client cannot see it, and that is the failure we want — a silent `undefined`
 * spreading through the UI is worse than a type error at the edge.
 *
 * Every mutating call returns the whole `Workspace`. That is deliberate on the server
 * side and it shapes this file: there are no partial updates to merge, so there is no
 * client-side reducer guessing what a toggle implied. The server decides, the client
 * renders.
 */

// ---------------------------------------------------------------------------------
// Pipeline configuration
// ---------------------------------------------------------------------------------

export type StepId =
  | "data_types"
  | "missing_values"
  | "duplicates"
  | "outliers"
  | "encoding"
  | "scaling"
  | "feature_selection"
  | "imbalance";

export type ScalerMethod = "standard" | "minmax" | "robust";
export type OutlierMethod = "iqr" | "zscore";
export type OutlierAction = "cap" | "remove" | "winsorize" | "flag";

export type PipelineConfig = {
  target: string | null;
  test_size: number;
  seed: number;
  excluded_columns: string[];
  data_types: { enabled: true; parse_dates: boolean; coerce_numeric: boolean };
  missing_values: {
    enabled: boolean;
    numeric_strategy:
      | "median"
      | "mean"
      | "constant"
      | "forward_fill"
      | "backward_fill"
      | "drop_rows";
    categorical_strategy:
      | "most_frequent"
      | "constant"
      | "forward_fill"
      | "backward_fill"
      | "drop_rows";
    numeric_fill_value: number;
    categorical_fill_value: string;
    drop_column_threshold: number;
  };
  duplicates: { enabled: boolean; subset: string[]; keep: "first" | "last" };
  outliers: {
    enabled: boolean;
    method: OutlierMethod;
    action: OutlierAction;
    iqr_multiplier: number;
    zscore_threshold: number;
    winsorize_quantile: number;
    columns: string[];
  };
  encoding: {
    enabled: boolean;
    binary_method: "label" | "onehot";
    low_cardinality_method: "onehot" | "ordinal" | "label";
    high_cardinality_method: "frequency" | "target" | "ordinal" | "drop";
    max_onehot_cardinality: number;
    handle_unknown: "ignore" | "error";
  };
  scaling: { enabled: boolean; method: ScalerMethod; columns: string[] };
  feature_selection: {
    enabled: boolean;
    variance_threshold: number | null;
    correlation_threshold: number | null;
    mutual_information: boolean;
    top_k: number | null;
  };
  imbalance: {
    enabled: boolean;
    action: "report" | "oversample" | "undersample" | "class_weight";
    ratio_threshold: number;
  };
};

// ---------------------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------------------

export type HealthDimension = {
  key: string;
  label: string;
  description: string;
  score: number;
  weight: number;
  contribution: number;
  facts: Record<string, unknown>;
  summary: string;
  status: "good" | "concern";
};

export type ClassBalance = {
  ratio: number;
  imbalanced: boolean;
  classes: { value: string; count: number; share: number }[];
  summary: string;
};

export type Health = {
  score: number;
  rating: string;
  dimensions: HealthDimension[];
  issues: { dimension: string; label: string; score: number; text: string; severity: string }[];
  class_balance: ClassBalance | null;
  formula: {
    description: string;
    terms: { label: string; score: number; weight: number; contribution: number }[];
    total: number;
  };
  rows: number;
  columns: number;
};

// ---------------------------------------------------------------------------------
// Steps, impact, compilation
// ---------------------------------------------------------------------------------

export type StepFacts = {
  values_affected?: number;
  columns_affected?: number;
  rows_affected?: number;
  per_column?: Record<string, number>;
  columns_to_drop?: string[];
  constant_columns?: string[];
  redundant_pairs?: string[][];
  scale_disparity?: number;
  widest_column?: string | null;
  narrowest_column?: string | null;
  columns_created?: number;
  ratio?: number;
  majority?: string;
  minority?: string;
  share?: number;
  /**
   * Data Type Detection only.
   *
   * `text_date_columns` is sent but is not measured — `impact.step_facts` initialises
   * it to zero and never increments it — so it is declared here to match the payload
   * and deliberately not displayed anywhere.
   */
  text_numeric_columns?: number;
  text_date_columns?: number;
};

export type StepView = {
  id: StepId;
  label: string;
  description: string;
  enabled: boolean;
  locked: boolean;
  explanation: string;
  summary: string;
  facts: StepFacts;
  options: Record<string, unknown>;
  status: "off" | "idle" | "active";
};

export type Severity = "none" | "low" | "moderate" | "high" | "blocking";

export type ImpactReport = {
  step: StepId;
  label: string;
  description: string;
  facts: StepFacts;
  consequences: string[];
  severity: Severity;
  reversible: boolean;
  enabling: boolean;
  current_score: number | null;
  projected_score: number | null;
  delta: number | null;
};

export type CompileError = {
  type: string;
  message: string;
  line: number | null;
  cause: string | null;
  suggestion: string | null;
  traceback: string;
};

export type StepReport = {
  step: string;
  action: string;
  rows: number;
  columns: number;
  detail: Record<string, unknown>;
  columns_affected: string[];
};

export type Comparison = {
  score: { before: number; after: number; delta: number };
  rows: { before: number; after: number; delta: number };
  columns: { before: number; after: number; delta: number };
  dimensions: { key: string; label: string; before: number; after: number; delta: number }[];
};

export type Compilation = {
  id: string;
  status: "success" | "error";
  source: "pipeline" | "editor";
  duration_ms: number;
  logs: { text: string }[];
  error: CompileError | null;
  result: {
    rows_before?: number;
    rows_after?: number;
    columns_before?: number;
    columns_after?: number;
    steps?: StepReport[];
    train_rows?: number | null;
    test_rows?: number | null;
    /** How the held-out rows were chosen. The evidence for the leakage claim. */
    split?: {
      train_rows: number | null;
      test_rows: number | null;
      stratified: boolean | null;
      test_size: number | null;
      seed: number | null;
    } | null;
    comparison?: Comparison;
  };
  health_before: Health | Record<string, never>;
  health_after: Health | Record<string, never>;
  sandbox: string;
  created_at: string;
};

export type SandboxStatus = {
  level: "os_sandbox" | "limits_only";
  label: string;
  detail: string;
  network_blocked: boolean;
  filesystem_isolated: boolean;
};

export type Workspace = {
  id: string;
  dataset: {
    id: string;
    filename: string;
    rows: number;
    columns: number;
    size_bytes: number;
    /** What ingestion detected — shown so a misread separator cannot stay silent. */
    delimiter: string;
    encoding: string;
  };
  config: PipelineConfig;
  code: string;
  generated_code: string;
  code_is_edited: boolean;
  code_is_authoritative: boolean;
  has_uncompiled_changes: boolean;
  steps: StepView[];
  step_order: StepId[];
  baseline_health: Health;
  latest_compilation: Compilation | null;
  sandbox: SandboxStatus;
  columns: string[];
  updated_at: string;
};

export type HistoryItem = {
  id: number;
  kind: string;
  summary: string;
  created_at: string;
  restorable: boolean;
};

export type PreviewCell = { value: unknown; missing: boolean; outlier: boolean };

export type PreviewPage = {
  which: "original" | "processed";
  columns: { name: string; dtype: string; kind: string; missing: number }[];
  rows: { index: number; cells: Record<string, PreviewCell> }[];
  page: number;
  page_size: number;
  total_rows: number;
  total_pages: number;
};

export type DatasetSummary = {
  id: string;
  filename: string;
  n_rows: number;
  n_columns: number;
  size_bytes: number;
  health_score: number;
  created_at: string;
};

// ---------------------------------------------------------------------------------
// Transport
// ---------------------------------------------------------------------------------

/**
 * An error carrying the server's sentence rather than a status code.
 *
 * Everything the backend refuses comes back as `{ "error": "..." }` written for a
 * person, so the UI can render `error.message` directly and never has to translate a
 * 422 into English of its own.
 */
export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}


// --------------------------------------------------------------------------------------
// The plan and the run
//
// The propose -> review -> execute cycle. A plan is a decision per column, versioned and
// never mutated; a run executes one version and keeps what it produced. These mirror
// `app/plan.py`, `app/planning_api.py` and `app/db.py` by hand — see `app/schemas.py`
// for why the contract is written down in two places rather than generated.
// --------------------------------------------------------------------------------------

export type PlanAction =
  | "keep"
  | "drop"
  | "impute_median"
  | "impute_mean"
  | "impute_mode"
  | "impute_constant"
  | "encode_binary"
  | "encode_onehot"
  | "encode_ordinal"
  | "encode_target"
  | "encode_frequency"
  | "datetime_expand"
  | "passthrough";

export type PlanWarning = {
  severity: "info" | "warn" | "critical";
  message: string;
  suggestion?: string;
  kind?: string;
  [key: string]: unknown;
};

export type ColumnPlan = {
  column: string;
  original_name: string | null;
  kind: string;
  dtype: string;
  action: PlanAction;
  params: Record<string, unknown>;
  reason: string;
  /** The measurements the decision was made from, so the reason can be checked. */
  stats: Record<string, number | string>;
  alternatives: PlanAction[];
  overridden: boolean;
  /** Where this column's action came from. `measured` means the deterministic planner
   *  decided it from this column's own statistics — the default, and what every column
   *  says when the advisory layer is off. `advised` means an advisory proposal was
   *  checked against this column's alternatives and adopted. `overridden` means the
   *  person reading this changed it, which outranks both. */
  provenance: "measured" | "advised" | "overridden";
  /** The advisor's own sentence about this column, kept apart from `reason` because
   *  `reason` is derived from the measurements and this is not. Present when the
   *  advisor said something, whether or not it changed anything. */
  advisor_reason: string | null;
  warning: PlanWarning | null;
  add_indicator: boolean;
  rare_categories: string[];
};

export type PlanOptions = {
  scaler: ScalerMethod | "none";
  outliers: "report" | "clip";
  missing_indicators: boolean;
  rare_category_rate: number;
  onehot_max_cardinality: number;
  power_transform_skewed: boolean;
  test_size: number;
  seed: number;
};

export type PlanVersion = {
  id: string;
  version: number;
  origin: string;
  n_overridden: number;
  created_at: string;
};

export type Plan = {
  id: string;
  dataset_id: string;
  version: number;
  parent_id: string | null;
  origin: "proposed" | "edited";
  target: string;
  task: string;
  n_columns: number;
  n_overridden: number;
  created_at: string;
  updated_at: string;
  columns: ColumnPlan[];
  options: PlanOptions;
  warnings: PlanWarning[];
  prepared: Record<string, number | boolean>;
  versions: PlanVersion[];
  /** Which actions each kind of column may take. Sent with the plan so the dropdowns
   *  cannot offer something the backend would refuse. */
  actions_for_kind: Record<string, PlanAction[]>;
  /** What the advisory layer contributed. Always present; `used: false` means every
   *  decision in this plan was measured, which is also what it says when the layer is
   *  switched off or could not be reached. */
  advisor: AdvisorBlock | null;
};

/** One proposal the advisor made, and what was done with it.
 *
 *  `agreed` and `adopted` are deliberately different: `agreed` means the advisor said
 *  what the measurement already said and changed nothing, `adopted` means its advice
 *  actually altered the plan. Collapsing them would make the layer look useful every
 *  time it was merely switched on. */
export type AdvisorDecision = {
  /** What was being decided: `target`, `task`, `health_narrative`, `warnings`, or
   *  `column:<name>` for one column. */
  field: string;
  proposed: unknown;
  adopted: unknown;
  outcome: "adopted" | "rejected" | "unavailable" | "agreed";
  /** Why this outcome, in our words — and for a rejection, the named threshold that
   *  ruled it out, so a reader can find where that decision lives. */
  reason: string;
  /** The advisor's own sentence, never merged with ours. */
  advisor_reason: string;
};

export type AdvisorBlock = {
  /** Whether the layer could be consulted at all: switched on, with a key, with the
   *  client library installed. */
  available: boolean;
  /** Whether anything it said survived arbitration and is reflected in this plan. */
  used: boolean;
  /** Written for the plan screen when `used` is false: why not, in a sentence that
   *  makes clear nothing is broken. */
  reason: string;
  model: string;
  /** True when this answer came from the one already on file for this exact dataset
   *  and question, which is what keeps the plan reproducible. */
  cached: boolean;
  latency_ms: number;
  tokens: { prompt: number; response: number };
  /** A paragraph about the health report, kept only if every number in it was one we
   *  computed and every column it names exists. */
  narrative: string;
  /** The advisor's own warnings, never merged into the plan's measured ones. */
  warnings: string[];
  /** Columns it raised for attention. Suggestions — nothing was removed on this. */
  flagged: Record<string, string>;
  decisions: AdvisorDecision[];
  /** Set by the dismiss route when the reader went back to the measured target. */
  dismissed?: boolean;
  target?: {
    /** What `detect_target` chose. Always computed, so going back is one click. */
    deterministic: string;
    adopted: string;
    proposed: string | null;
  };
  task?: { deterministic: string; adopted: string; proposed: string | null };
};

/** Whether the advisory layer is usable, and what it has cost. Never carries the key
 *  or anything derived from it. */
export type AdvisorStatus = {
  available: boolean;
  enabled: boolean;
  model: string;
  reason: string;
  calls: number;
  cache_hits: number;
  errors: number;
};

export type DriftFeature = {
  column: string;
  statistic: number;
  p_value: number;
  severity: string;
  message: string;
  suggestion: string;
};

export type RunChecks = {
  drift?: {
    flagged: number;
    tested: number;
    skipped: number;
    threshold: number;
    features: DriftFeature[];
    note: string;
  };
  balance?: {
    classes: {
      value: string;
      train_count: number;
      test_count: number;
      train_share: number;
      test_share: number;
      delta: number;
    }[];
    /** Sent by the server; declared so the narrative can read them. */
    train_rows?: number;
    test_rows?: number;
    balanced?: boolean;
    warnings: PlanWarning[];
  } | null;
  baseline?: {
    task: string;
    metric: string;
    folds: number;
    /** Every model tried, keyed by name. The two named below come out of it. */
    scores?: Record<string, number>;
    baseline: number;
    model: string;
    model_score: number;
    lift: number;
    severity: string;
    verdict: string;
    note: string;
  } | null;
};

/**
 * One family's row in the leaderboard.
 *
 * `status` is first because everything else depends on it: a row that did not succeed
 * has a `reason` and no metrics, and rendering a metric without checking would print
 * `undefined` where an explanation belongs. There is deliberately no score field on a
 * failed row — the backend records a reason rather than a zero, and this type refuses
 * to offer a number that would be a fabrication.
 */
export type ModelRow = {
  family: string;
  label: string;
  rank: number | null;
  status: "succeeded" | "failed" | "skipped";
  reason?: string;
  metrics?: Record<string, number | number[][] | string[] | null>;
  primary_metric_value: number | null;
  n_train_rows_used?: number;
  n_train_rows_available?: number;
  sampled?: boolean;
  sampling_note?: string;
  n_features?: number;
  train_ms?: number;
  beats_baseline?: boolean;
  margin_over_baseline?: number;

  // ---------------------------------------------------------------------------------
  // Cross-validation. Every field below is optional, and that is load-bearing rather
  // than lazy: leaderboards stored before cross-validation existed are replayed from the
  // database by the reuse path, and they have none of these keys. The UI reads each one
  // defensively for that reason — a historical run must render as a leaderboard with
  // less detail, never as a broken one.
  // ---------------------------------------------------------------------------------

  /** Mean of the primary metric across folds, measured inside the training rows only.
   *  This, not `primary_metric_value`, is what the ranking is built from. */
  cv_mean?: number | null;
  /** Spread across folds, as a population standard deviation. Small means the score
   *  does not depend much on which rows the model happened to see. */
  cv_std?: number | null;
  /** Every fold's score, so the mean can be checked rather than taken on trust. */
  cv_scores?: number[];
  cv_folds?: number;
  cv_feasible?: boolean;
  cv_reason?: string;
  cv_failed_folds?: number;
  /** False throughout, and shown rather than hidden: the column transformations were
   *  fitted once on the whole training partition by the preprocessing stage, so folds
   *  share them. See `services/evaluation.py`. */
  preprocessing_fitted_per_fold?: boolean;

  /** The primary metric on the rows the model was fitted on. Never ranked by. */
  train_score?: number | null;
  /** `train_score` minus `cv_mean`. Large means the model knows its training rows
   *  better than it knows the pattern behind them. */
  generalization_gap?: number | null;
  /** How long one prediction pass over the held-out rows took. */
  inference_ms?: number;
  inference_rows?: number;

  /** The heuristic reading of the two scores above. `verdict` is one of a closed set;
   *  `detail` is the sentence to show; `evidence` is what it was derived from. The
   *  wording is hedged on purpose — these are thresholds, not proofs. */
  diagnosis?: {
    verdict:
      | "good_generalization"
      | "overfitting"
      | "underfitting"
      | "unstable"
      | "insufficient_evidence";
    label: string;
    detail: string;
    evidence: Record<string, number | null>;
  };
  /** True on exactly one row: the model the selection rules chose. */
  recommended?: boolean;
};

export type Leaderboard = {
  task: string;
  primary_metric: string;
  best_family: string | null;
  /**
   * How the recommendation was reached.
   *
   * `basis` is `"cv"` when the ordering came from cross-validated scores and
   * `"fallback"` when nothing could be cross-validated and the held-out score had to
   * order the table instead — a distinction the interface shows, because in the second
   * case the winner was chosen with the same rows it is scored on. Absent on
   * leaderboards stored before this existed.
   */
  selection?: {
    order: string[];
    recommended: string | null;
    basis: "cv" | "fallback";
    tie_tolerance: number;
    /** Families whose CV mean was within `tie_tolerance` of the leader, so the
     *  tie-break rules decided between them. */
    contenders: string[];
    /** Deterministic and rule-based. No model wrote this sentence. */
    explanation: string;
  };
  /**
   * The strongest trivial model, not the conventional one.
   *
   * `strategy` names which of the dummies set the bar. Several are scored and the best
   * wins, because a single majority-class dummy is a far weaker bar than it looks under
   * a macro average — measured on a no-signal dataset, it let all six families claim to
   * beat it while sitting at 0.50 ROC-AUC.
   */
  baseline: {
    status: string;
    estimator?: string;
    strategy?: string;
    metrics?: Record<string, number | number[][] | string[] | null>;
    strategies?: Record<
      string,
      { status: string; metrics?: Record<string, number | number[][] | string[] | null>; reason?: string }
    >;
    note?: string;
    reason?: string;
  };
  /** Measured, not assumed — see `services/training.py`. */
  concurrency: {
    workers: number;
    submitted: number;
    max_observed_overlap: number;
    wall_clock_ms: number;
    /** From the first fit starting to the last one ending — the window the fits
     *  occupied, and the only span comparable with `summed_model_ms`. */
    fit_window_ms: number;
    /** What the executor itself cost: queueing, dispatch, assembly. Reported beside
     *  the speedup rather than folded into it. */
    overhead_ms: number;
    summed_model_ms: number;
    speedup_vs_serial: number | null;
    executor: string;
    threads_per_model: number;
    note: string;
  };
  duration_ms: number;
  split: { n_train_rows: number; n_test_rows: number; n_features: number };
  seed: number;
  notes: string[];
  models: ModelRow[];
  explanation_method: string | null;
  /**
   * Present only when this leaderboard was served from a previous identical experiment
   * instead of being fitted. Absent on a leaderboard that was actually trained, so
   * `board.reuse` is the test for "were these numbers produced just now".
   */
  reuse?: {
    reused: boolean;
    cached_result_id: string;
    source_run_id: string;
    source_filename: string;
    source_dataset_id: string;
    first_trained_at: string | null;
    best_family: string;
    primary_metric: string;
    primary_metric_value: number | null;
    original_training_ms: number;
    hits_before_this_one: number;
    content_hash: string;
    fingerprint_version: number;
  };
};

/**
 * The winning model's global explanation.
 *
 * `is_shap` exists so the interface cannot print a SHAP heading over permutation
 * importances. Read it, not `method`, when choosing wording.
 */
export type Explanation = {
  status: "succeeded" | "failed" | "unavailable";
  family?: string;
  label?: string;
  reason?: string;
  method: "shap_tree" | "shap_linear" | "permutation" | null;
  is_shap: boolean;
  method_label?: string;
  explainer?: string;
  shap_available?: boolean;
  shap_version?: string | null;
  fallback_reason?: string | null;
  n_rows_used?: number;
  n_rows_available?: number;
  sampled?: boolean;
  sampling_note?: string;
  n_features?: number;
  features?: { feature: string; value: number }[];
};

export type Recommendation = {
  run_id: string;
  task: string;
  /** Non-null when the engine refused to rank. A refusal is incomplete, not a result. */
  declined: { reason: string; detail?: string } | string | null;
  corpus: { stored: number; considered: number; metafeature_version: number };
  ranking: {
    family: string;
    label: string;
    score: number;
    neighbours_scored: number;
    spread: number;
  }[];
  neighbours: {
    dataset: string;
    similarity: number;
    best_family: string;
    n_rows: number;
    n_cols: number;
    metric: string;
    scores: Record<string, number>;
  }[];
  rationale: string[];
};

export type Run = {
  id: string;
  /**
   * `queued` is a run that exists but has not been picked up yet — the work happens in
   * a worker process, and it may sit behind other people's runs before it starts. It
   * is a separate state from `running` on purpose: the two look identical to someone
   * waiting, and only one of them means a machine is actually doing something.
   */
  status: "queued" | "running" | "succeeded" | "failed";
  dataset_id: string;
  plan_id: string;
  plan_version: number;
  created_at: string;
  completed_at: string | null;
  duration_ms: number;
  target: string;
  task: string;
  split: {
    test_size: number;
    seed: number;
    stratified: boolean;
    train_rows: number;
    test_rows: number;
  };
  n_features: number;
  output_hash: string | null;
  artifacts: string[];
  error: { type: string; message: string } | null;
  warnings: PlanWarning[];
  checks: RunChecks;
  /** The inference contract. Typed loosely except for the part the explanation screen
   *  reads: `feature_sources` maps each output feature back to the column it came
   *  from, which is what lets "department_CSE" be shown as part of "department". */
  feature_schema: {
    feature_sources?: Record<string, string | null>;
    output_features?: string[];
    n_features?: number;
    [key: string]: unknown;
  };
};


export type Histogram =
  | { kind: "numeric"; bins: number; edges: number[]; counts: number[] }
  | { kind: "categorical"; labels: string[]; counts: number[]; other: number };

export type ColumnProfile = {
  column: string;
  kind: string;
  kind_label: string;
  dtype: string;
  n_missing: number;
  missing_rate: number;
  n_unique: number;
  unique_rate: number;
  n_rows: number;
  outliers: { count: number; share: number; lower: number; upper: number } | null;
  stats: Record<string, number | boolean> | null;
  /** Bin counts computed server-side — the browser holds one page of rows and would
   *  draw a different distribution on every page. */
  histogram: Histogram | null;
  top_values: { value: string; count: number; share: number }[];
  flags: string[];
  is_target: boolean;
  used: boolean;
  excluded_reason: string | null;
};

export type DatasetProfile = {
  dataset_id: string;
  n_rows: number;
  n_columns: number;
  duplicate_rows: number;
  columns: ColumnProfile[];
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(
      "Could not reach the server. Check that the API is running on port 8000.",
      0,
    );
  }

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail =
      body?.error ??
      body?.detail ??
      `The server returned ${response.status}. Try again, or check the API logs.`;
    throw new ApiError(
      typeof detail === "string" ? detail : JSON.stringify(detail),
      response.status,
    );
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

const put = (body: unknown): RequestInit => ({ ...json(body), method: "PUT" });

// ---------------------------------------------------------------------------------
// Calls
// ---------------------------------------------------------------------------------

export const api = {
  async uploadDataset(file: File, onProgress?: (fraction: number) => void): Promise<DatasetSummary> {
    const form = new FormData();
    form.append("file", file);

    // XMLHttpRequest rather than fetch: upload progress is the one thing fetch still
    // cannot report, and a large file with no progress bar looks like a hang.
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/datasets");
      xhr.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable && onProgress) onProgress(event.loaded / event.total);
      });
      xhr.addEventListener("load", () => {
        let body: Record<string, unknown> | null = null;
        try {
          body = JSON.parse(xhr.responseText);
        } catch {
          body = null;
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(body as unknown as DatasetSummary);
        } else {
          reject(
            new ApiError(
              (body?.error as string) ??
                (body?.detail as string) ??
                `Upload failed with status ${xhr.status}.`,
              xhr.status,
            ),
          );
        }
      });
      xhr.addEventListener("error", () =>
        reject(new ApiError("The upload failed before it reached the server.", 0)),
      );
      xhr.send(form);
    });
  },

  listDatasets: () => request<DatasetSummary[]>("/api/datasets"),

  // --- the plan and the run ---------------------------------------------------------

  proposePlan: (datasetId: string, goal: string, target?: string) =>
    request<Plan>(`/api/datasets/${datasetId}/plan`, json({ goal, target: target ?? null })),

  readPlan: (datasetId: string, version?: number) =>
    request<Plan>(
      `/api/datasets/${datasetId}/plan${version ? `?version=${version}` : ""}`,
    ),

  /** Applies the user's changes as a NEW version; the plan named here is unchanged. */
  editPlan: (
    planId: string,
    columns: Record<string, { action: PlanAction }>,
    options?: Partial<PlanOptions>,
  ) => request<Plan>(`/api/plans/${planId}`, put({ columns, options: options ?? null })),

  /**
   * Queue a run of this plan. Resolves as soon as the run row exists and the work is
   * queued — with a run whose status is `queued`, not a finished one. Watch the
   * progress stream for the narration and re-read the run with `readRun` when it is
   * over; `PlanReview.execute` is the worked example.
   */
  runPlan: (planId: string, stream?: string) =>
    request<Run>(`/api/plans/${planId}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stream: stream ?? null }),
    }),

  listRuns: (datasetId: string) =>
    request<{ dataset_id: string; runs: Run[] }>(`/api/datasets/${datasetId}/runs`),

  readRun: (runId: string) => request<Run>(`/api/runs/${runId}`),

  readProfile: (datasetId: string) =>
    request<DatasetProfile>(`/api/datasets/${datasetId}/profile`),

  artifactUrl: (runId: string, name: string) => `/api/runs/${runId}/artifacts/${name}`,

  // --- training, explainability and the recommendation ------------------------------
  //
  // There is one way to train, and it is a job. `startTrainingJob` returns as soon as
  // the work is queued and reports the six fits on a stream; the leaderboard is read
  // with `readModels` once the job has succeeded.
  //
  // It used to be two. A synchronous `trainRun` held the request open for the length
  // of the fitting and handed back the finished leaderboard, which was simpler for one
  // person on their own machine and untenable for more than one — the models were
  // fitted inside the process answering HTTP. Both it and the endpoint behind it are
  // gone, so there is no longer a path by which a model is fitted anywhere but a Celery
  // worker. The broker costs something, and that cost is reported rather than hidden:
  // see `concurrency` on the leaderboard, which separates the queue's own overhead
  // from the fitting.

  readModels: (runId: string) => request<Leaderboard>(`/api/runs/${runId}/models`),

  readExplanation: (runId: string) =>
    request<Explanation>(`/api/runs/${runId}/explanation`),

  recommendation: (runId: string) =>
    request<Recommendation>(`/api/runs/${runId}/recommendation`),

  /** Everything this run produced, in one archive. A plain link — no fetch needed. */
  bundleUrl: (runId: string) => `/api/runs/${runId}/bundle.zip`,

  deleteDataset: (datasetId: string) =>
    request<{
      deleted: boolean;
      filename: string;
      artifacts_removed: number;
      artifacts_orphaned: string[];
    }>(`/api/datasets/${datasetId}`, { method: "DELETE" }),


  openWorkspace: (datasetId: string) =>
    request<Workspace>(`/api/workspaces/from-dataset/${datasetId}`, { method: "POST" }),

  readWorkspace: (id: string) => request<Workspace>(`/api/workspaces/${id}`),

  updateConfig: (id: string, config: PipelineConfig, summary = "") =>
    request<Workspace>(`/api/workspaces/${id}/config`, put({ config, summary })),

  updateCode: (id: string, code: string) =>
    request<Workspace>(`/api/workspaces/${id}/code`, put({ code })),

  resetCode: (id: string) =>
    request<Workspace>(`/api/workspaces/${id}/code/reset`, { method: "POST" }),

  previewImpact: (id: string, step: StepId, enabled: boolean) =>
    request<ImpactReport>(`/api/workspaces/${id}/impact`, json({ step, enabled })),

  compile: (id: string, source: "auto" | "pipeline" | "editor" = "auto") =>
    request<{ compilation: Compilation; workspace: Workspace }>(
      `/api/workspaces/${id}/compile`,
      json({ source }),
    ),

  compilations: (id: string) => request<Compilation[]>(`/api/workspaces/${id}/compilations`),

  health: (id: string) => request<Health>(`/api/workspaces/${id}/health`),

  history: (id: string) => request<HistoryItem[]>(`/api/workspaces/${id}/history`),

  restore: (id: string, entryId: number) =>
    request<Workspace>(`/api/workspaces/${id}/history/${entryId}/restore`, { method: "POST" }),

  preview: (
    id: string,
    options: {
      which?: "original" | "processed";
      page?: number;
      pageSize?: number;
      search?: string;
      sort?: string;
      descending?: boolean;
    } = {},
  ) => {
    const query = new URLSearchParams({
      which: options.which ?? "original",
      page: String(options.page ?? 1),
      page_size: String(options.pageSize ?? 25),
      search: options.search ?? "",
      sort: options.sort ?? "",
      descending: String(options.descending ?? false),
    });
    return request<PreviewPage>(`/api/workspaces/${id}/preview?${query}`);
  },

  downloadUrl: (id: string, what: string) => `/api/workspaces/${id}/download/${what}`,

  /** Start training as a job. Returns as soon as the chord is queued, not when the
   *  leaderboard is ready. There is one executor — the Celery workers — so there is
   *  nothing to choose; `force` skips Stage 8's stored result and fits anyway. */
  startTrainingJob: (runId: string, force = false) =>
    request<TrainingJob>(`/api/runs/${runId}/training-jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force }),
    }),

  /** Whether the advisor is on, and what it has done. Safe to call at any time. */
  advisorStatus: () => request<AdvisorStatus>("/api/advisor/status"),

  /** Go back to the target measured from the file, and stop re-offering the advice.
   *  Writes a new plan version, so taking the advice again is still in the history. */
  dismissAdvice: (datasetId: string) =>
    request<Plan>(`/api/datasets/${datasetId}/advisor/dismiss`, { method: "POST" }),

  readTrainingJob: (jobId: string) =>
    request<TrainingJob>(`/api/training-jobs/${jobId}`),

  listTrainingJobs: (runId: string) =>
    request<{ run_id: string; jobs: TrainingJob[] }>(`/api/runs/${runId}/training-jobs`),

  /** The questions this dataset could answer, best-fitting first. Measured from the
   *  file, then reworded by the advisor where one is available. */
  problems: (datasetId: string, limit = 8) =>
    request<ProblemList>(`/api/datasets/${datasetId}/problems?limit=${limit}`),

  /** Whether training this run would be served from a previous identical experiment.
   *  Asked before the user commits, so the button can say what it will actually do. */
  reuseStatus: (runId: string) => request<ReuseStatus>(`/api/runs/${runId}/reuse`),

  /** The run's own execution log, step by step. What the replay is built from — so the
   *  replay can only ever show things that actually happened. */
  readLog: (runId: string) => request<LogRecord[]>(`/api/runs/${runId}/artifacts/log`),
};

// ---------------------------------------------------------------------------------
// Stage 2 — the questions this dataset could answer
// ---------------------------------------------------------------------------------

/**
 * One prediction problem the file supports.
 *
 * `provenance` says where the *wording* came from, never whether the problem is real:
 * a problem is only on this list because the server measured that the file supports it.
 * So `measured` is not a lesser option, it is a plainer one.
 */
export interface Problem {
  id: string;
  target: string;
  /** What the planner is given. */
  task: "classification" | "regression";
  kind: "binary_classification" | "multiclass_classification" | "regression";
  title: string;
  /** Why this column can be a target at all. Always present. */
  reason: string;
  /** What the answer would be good for. Only the advisor can say this, so it is often
   *  empty — render it conditionally, never with a placeholder. */
  usefulness: string;
  /** True and unwelcome things: blanks, lopsided classes, too many classes. */
  caveats: string[];
  /** Orders the list. Never shown as a percentage: it is not an accuracy. */
  fit: number;
  n_unique: number;
  missing_rate: number;
  balance: TargetBalance | null;
  provenance: "measured" | "advisor";
}

/**
 * How lopsided a classification target is.
 *
 * Distinct from `ClassBalance` on purpose: that one describes the health report's view
 * and has no class count, and widening it would change a type four other screens read.
 */
export interface TargetBalance {
  ratio: number;
  imbalanced: boolean;
  threshold: number;
  n_classes: number;
  classes: { value: string; count: number; share: number }[];
  summary?: string;
}

/** A column that cannot be a target, and the reason. Part of the answer, not an
 *  omission: a reader looking for a missing column is owed the reason. */
export interface NotPredictable {
  column: string;
  reason: string;
}

export interface ProblemList {
  problems: Problem[];
  not_predictable: NotPredictable[];
  imbalance_threshold: number;
  max_classes: number;
  advisor: {
    used: boolean;
    reason: string;
    /** One line on what the dataset appears to be about. Empty without an advisor. */
    subject: string;
    decisions: { target: string; adopted: boolean; why: string; title?: string }[];
    latency_ms: number;
    model: string;
  } | null;
}

// ---------------------------------------------------------------------------------
// Stage 8 — whether this experiment has already been run
// ---------------------------------------------------------------------------------

/**
 * Whether training this run would be answered from the database.
 *
 * `available` false is the ordinary case and always carries a `reason`, so the screen
 * can explain why nothing is being reused rather than saying nothing.
 */
export interface ReuseStatus {
  available: boolean;
  reason?: string;
  reused?: boolean;
  cached_result_id?: string;
  source_run_id?: string;
  source_filename?: string;
  source_dataset_id?: string;
  first_trained_at?: string | null;
  best_family?: string;
  primary_metric?: string;
  primary_metric_value?: number | null;
  original_training_ms?: number;
  hits_before_this_one?: number;
  content_hash?: string;
}

// ---------------------------------------------------------------------------------
// Stage 5 — the execution log, which is what the replay is built from
// ---------------------------------------------------------------------------------

/**
 * One step a run took, exactly as it was recorded while it happened.
 *
 * This is the `log.json` artifact, not a summary of it. Every sentence in `reason` is
 * the server's own, derived from the user's data; the replay renders them verbatim and
 * never rewrites or shortens one. `before` and `after` are loosely typed on purpose —
 * each stage records what is meaningful for that stage, and a union of eight shapes
 * would be a type that every reader had to narrow before it told them anything.
 */
export interface LogRecord {
  run_id: string;
  seq: number;
  /** `prepare` | `split` | `columns` | `fit` | `checks` | `verify` */
  stage: string;
  step: string;
  /** Empty or null for a step that is not about one column. */
  column: string | null;
  action: string;
  params: Record<string, unknown>;
  /** The server's own sentence. Rendered as written. */
  reason: string;
  before: Record<string, unknown>;
  after: Record<string, unknown>;
  severity: "info" | "warn" | "danger";
  overridden: boolean;
}

// ---------------------------------------------------------------------------------
// Watching a run happen
// ---------------------------------------------------------------------------------

/** The phases a preprocessing run reports. Mirrors `app.progress.PREPROCESS_PHASES`. */
export type RunPhase =
  | "run"
  | "repair"
  | "split"
  | "impute"
  | "encode"
  | "derive"
  | "drop"
  | "keep"
  | "fit"
  | "check"
  | "verify"
  | "assemble";

/**
 * One thing that happened during a run, as it happened.
 *
 * `fact` is the server's own sentence, derived from the data — the same string the step
 * log shows afterwards. Nothing in the interface should rewrite it, summarise it, or
 * substitute a friendlier phrasing: the whole value of showing the work is that what
 * scrolls past during the run and what is on record afterwards are one text.
 *
 * Named `RunProgressEvent` rather than `ProgressEvent` because the DOM already has one.
 */
export interface RunProgressEvent {
  seq: number;
  at: number;
  scope: "preprocess" | "train";
  phase: RunPhase;
  subject: string;
  state: "started" | "finished" | "skipped" | "failed";
  fact: string;
  evidence: Record<string, unknown>;
  /** Where the run is in the column list, when the event is about a column. */
  progress: { done: number; total: number } | null;
}

/** A token naming a stream before the run that fills it exists. */
export function progressToken(): string {
  return `w${crypto.randomUUID().replaceAll("-", "").slice(0, 24)}`;
}

/**
 * Watch a stream, and call `onEvent` for each thing that happens.
 *
 * Returns a function that stops watching. Two details worth knowing:
 *
 * `EventSource` reconnects on its own and sends `Last-Event-ID`, so a dropped
 * connection resumes rather than replaying — the server honours it. But it also
 * reconnects after the server closes the stream deliberately at the end of a run,
 * which would reopen a finished stream forever; so the terminal event closes it from
 * this side, and `onDone` fires exactly once.
 *
 * Nothing here retries a run or infers one failed. A stream that stops saying anything
 * means the transport stopped, not that the work did, and the run resource is the
 * authority on what happened.
 */
// ---------------------------------------------------------------------------------
// Training jobs
// ---------------------------------------------------------------------------------

/** One attempt to train the six families. */
export type TrainingJob = {
  id: string;
  run_id: string;
  status: "queued" | "running" | "succeeded" | "failed";
  /** What actually ran it, recorded rather than inferred: `celery` when the six
   *  families were fitted on the workers, `cache` when a stored experiment answered
   *  it and nothing was fitted. */
  backend: string;
  dispatch_id: string | null;
  created_at: string | null;
  started_at: string | null;
  completed_at: string | null;
  duration_ms: number;
  error: { type: string; message: string } | null;
};

/** The phases a training job reports. Mirrors `app.services.jobs.TRAIN_PHASES`. */
export type TrainPhase =
  | "job"
  | "queued"
  | "fit"
  | "score"
  | "baseline"
  | "assemble"
  | "explain"
  /** Stage 8: this job served a stored experiment and fitted nothing. A phase of its
   *  own rather than a kind of `assemble`, because it is the one phase that reports
   *  work *not* happening — a reader asking why a job finished in 40 ms should find a
   *  line that says so. Mirrors `jobs.TRAIN_PHASES`. */
  | "reuse";

/**
 * One thing that happened during a training job.
 *
 * The same shape as `RunProgressEvent` — same fields, same meanings — so one renderer
 * can read a preprocessing run and a training job without knowing which it has.
 * `scope` is what tells them apart.
 */
export interface TrainProgressEvent extends Omit<RunProgressEvent, "scope" | "phase"> {
  scope: "train";
  phase: TrainPhase;
}

export function watchProgress(
  streamId: string,
  handlers: {
    onEvent: (event: RunProgressEvent) => void;
    onDone?: (last: RunProgressEvent | null) => void;
    onError?: () => void;
  },
  byRunId = false,
): () => void {
  const path = byRunId
    ? `/api/runs/${streamId}/stream`
    : `/api/progress/${streamId}`;
  const source = new EventSource(path);
  let finished = false;
  let last: RunProgressEvent | null = null;

  const stop = () => {
    if (finished) return;
    finished = true;
    source.close();
  };

  source.addEventListener("progress", (message) => {
    let event: RunProgressEvent;
    try {
      event = JSON.parse((message as MessageEvent<string>).data) as RunProgressEvent;
    } catch {
      return;
    }
    last = event;
    handlers.onEvent(event);
    if (event.phase === "run" && (event.state === "finished" || event.state === "failed")) {
      stop();
      handlers.onDone?.(event);
    }
  });

  source.addEventListener("error", () => {
    // EventSource reports a closed connection as an error, including the clean close
    // that follows a run's last event. Only an error before the terminal event is one.
    if (finished) return;
    if (source.readyState === EventSource.CLOSED) {
      stop();
      handlers.onError?.();
    }
  });

  return () => {
    const wasFinished = finished;
    stop();
    if (!wasFinished) handlers.onDone?.(last);
  };
}


/**
 * Watch a training job, and call `onEvent` for each thing that happens.
 *
 * The same contract as `watchProgress`, against the job's own stream. Kept separate
 * only because the path differs; the events are the same shape and the terminal rule
 * is the same — `phase: "job"` with a `finished` or `failed` state ends it.
 */
export function watchTrainingJob(
  jobId: string,
  handlers: {
    onEvent: (event: TrainProgressEvent) => void;
    onDone?: (last: TrainProgressEvent | null) => void;
    onError?: () => void;
  },
): () => void {
  const source = new EventSource(`/api/training-jobs/${jobId}/stream`);
  let finished = false;
  let last: TrainProgressEvent | null = null;

  const stop = () => {
    if (finished) return;
    finished = true;
    source.close();
  };

  source.addEventListener("progress", (message) => {
    let event: TrainProgressEvent;
    try {
      event = JSON.parse((message as MessageEvent<string>).data) as TrainProgressEvent;
    } catch {
      return;
    }
    last = event;
    handlers.onEvent(event);
    if (event.phase === "job" && (event.state === "finished" || event.state === "failed")) {
      stop();
      handlers.onDone?.(event);
    }
  });

  source.addEventListener("error", () => {
    if (finished) return;
    if (source.readyState === EventSource.CLOSED) {
      stop();
      handlers.onError?.();
    }
  });

  return () => {
    const wasFinished = finished;
    stop();
    if (!wasFinished) handlers.onDone?.(last);
  };
}
