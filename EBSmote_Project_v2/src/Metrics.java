import java.util.Arrays;

/**
 * Evaluation metrics from Section III-C of the paper (minority class = positive = 1).
 *
 *   Type I accuracy  = TP / (TP + FN)   (recall / sensitivity)        Formula (3)
 *   Type II accuracy = TN / (FP + TN)   (specificity)                 Formula (4)
 *   Precision        = TP / (TP + FP)                                 Formula (5)
 *   AUROC            = area under the ROC curve
 *   AUPRC            = area under the precision-recall curve
 *                      (computed as "average precision", like scikit-learn)
 *
 * Undefined ratios (e.g. precision when nothing is predicted positive) are 0.
 */
public final class Metrics {

    private Metrics() {
    }

    public static final class Result {
        public double typeI, typeII, precision, auroc, auprc;
        public int tp, fn, fp, tn;
    }

    /**
     * @param scores    higher = more likely minority
     * @param threshold score > threshold  => predicted minority
     */
    public static Result evaluate(double[] scores, int[] y, double threshold) {
        Result r = new Result();
        for (int i = 0; i < y.length; i++) {
            boolean pred = scores[i] > threshold;
            if (y[i] == 1) {
                if (pred) r.tp++; else r.fn++;
            } else {
                if (pred) r.fp++; else r.tn++;
            }
        }
        r.typeI = div(r.tp, r.tp + r.fn);
        r.typeII = div(r.tn, r.tn + r.fp);
        r.precision = div(r.tp, r.tp + r.fp);
        r.auroc = auroc(scores, y);
        r.auprc = auprc(scores, y);
        return r;
    }

    private static double div(double a, double b) {
        return b == 0 ? 0.0 : a / b;
    }

    /** Area under ROC = Mann-Whitney U / (P*N), ties get average rank. NaN if a class is missing. */
    public static double auroc(double[] s, int[] y) {
        int n = s.length;
        long pos = 0;
        for (int v : y) pos += v;
        long neg = n - pos;
        if (pos == 0 || neg == 0) return Double.NaN;
        Integer[] idx = order(s);
        double rankSumPos = 0;
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && s[idx[j + 1]] == s[idx[i]]) j++;
            double avgRank = (i + j) / 2.0 + 1; // 1-based average rank of the tie group
            for (int k = i; k <= j; k++)
                if (y[idx[k]] == 1) rankSumPos += avgRank;
            i = j + 1;
        }
        double u = rankSumPos - pos * (pos + 1) / 2.0;
        return u / ((double) pos * neg);
    }

    /** Average precision: sum over thresholds of (R_k - R_{k-1}) * P_k, ties handled as one threshold. */
    public static double auprc(double[] s, int[] y) {
        int n = s.length;
        long pos = 0;
        for (int v : y) pos += v;
        if (pos == 0) return Double.NaN;
        Integer[] idx = order(s);
        Arrays.sort(idx, (a, b) -> Double.compare(s[b], s[a])); // descending
        double ap = 0, prevRecall = 0;
        long tp = 0, seen = 0;
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && s[idx[j + 1]] == s[idx[i]]) j++;
            for (int k = i; k <= j; k++) {
                if (y[idx[k]] == 1) tp++;
                seen++;
            }
            double precision = (double) tp / seen;
            double recall = (double) tp / pos;
            ap += (recall - prevRecall) * precision;
            prevRecall = recall;
            i = j + 1;
        }
        return ap;
    }

    private static Integer[] order(double[] s) {
        Integer[] idx = new Integer[s.length];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> Double.compare(s[a], s[b])); // ascending
        return idx;
    }
}
