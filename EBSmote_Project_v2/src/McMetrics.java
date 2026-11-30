/**
 * Multiclass versions of the paper's metrics. For every class c the problem is "c versus the rest"
 * (one-vs-rest) and the K values are averaged (macro average, every class counts the same).
 *
 *   Type I   accuracy  (macro) = mean_c TP_c / (TP_c + FN_c)      = macro recall = balanced accuracy
 *   Type II  accuracy  (macro) = mean_c TN_c / (TN_c + FP_c)      = macro specificity
 *   Precision          (macro) = mean_c TP_c / (TP_c + FP_c)      (0 if class c is never predicted)
 *   F1                 (macro) = mean_c 2 P_c R_c / (P_c + R_c)   (0 if P_c + R_c = 0)
 *   G-mean                     = (prod_c R_c)^(1/K)               geometric mean of the K recalls
 *   AUROC / AUPRC      (macro) = mean_c Metrics.auroc / Metrics.auprc of score column c against "class == c"
 *   Accuracy                   = overall fraction correct (reported for reference only; misleading for imbalance)
 *
 * Predicted class = argmax of the score row (ties -> lowest class index). Classes that are absent from the
 * evaluated labels are skipped in the averages. For K = 2 Type I / II are the mean of both classes' recall /
 * specificity, i.e. NOT the minority-only values of the binary metrics.
 */
final class McMetrics {

    static final String[] NAMES = { "MacroTypeI", "MacroTypeII", "MacroPrecision", "MacroF1", "GMean", "MacroAUPRC",
            "MacroAUROC", "Accuracy" };

    private McMetrics() {
    }

    static final class Result {
        final double[] m = new double[NAMES.length];   // fractions 0..1
        double[] recall;                               // per class (NaN if the class is absent)
        int[][] confusion;                             // [true][predicted]
    }

    static Result evaluate(double[][] scores, int[] y, int k) {
        int n = y.length;
        int[] pred = McModel.predict(scores);
        int[][] cm = new int[k][k];
        for (int i = 0; i < n; i++) cm[y[i]][pred[i]]++;
        Result r = new Result();
        r.confusion = cm;
        r.recall = new double[k];
        double sRec = 0, sSpec = 0, sPrec = 0, sF1 = 0, sLogRec = 0, sAup = 0, sAuc = 0;
        int cRec = 0, cAup = 0, cAuc = 0;
        boolean zeroRecall = false;
        int correct = 0;
        for (int c = 0; c < k; c++) {
            correct += cm[c][c];
            int tp = cm[c][c], fn = 0, fp = 0;
            for (int j = 0; j < k; j++) {
                if (j != c) {
                    fn += cm[c][j];
                    fp += cm[j][c];
                }
            }
            int tn = n - tp - fn - fp;
            int support = tp + fn;
            if (support == 0) {
                r.recall[c] = Double.NaN;
                continue;
            }
            double rec = (double) tp / support;
            double spec = (tn + fp) == 0 ? 0 : (double) tn / (tn + fp);
            double prec = (tp + fp) == 0 ? 0 : (double) tp / (tp + fp);
            double f1 = (prec + rec) == 0 ? 0 : 2 * prec * rec / (prec + rec);
            r.recall[c] = rec;
            sRec += rec;
            sSpec += spec;
            sPrec += prec;
            sF1 += f1;
            if (rec == 0) zeroRecall = true; else sLogRec += Math.log(rec);
            cRec++;

            int[] yb = new int[n];
            double[] sc = new double[n];
            for (int i = 0; i < n; i++) {
                yb[i] = y[i] == c ? 1 : 0;
                sc[i] = scores[i][c];
            }
            double auc = Metrics.auroc(sc, yb), ap = Metrics.auprc(sc, yb);
            if (!Double.isNaN(auc)) { sAuc += auc; cAuc++; }
            if (!Double.isNaN(ap)) { sAup += ap; cAup++; }
        }
        r.m[0] = sRec / cRec;
        r.m[1] = sSpec / cRec;
        r.m[2] = sPrec / cRec;
        r.m[3] = sF1 / cRec;
        r.m[4] = zeroRecall ? 0.0 : Math.exp(sLogRec / cRec);
        r.m[5] = cAup == 0 ? Double.NaN : sAup / cAup;
        r.m[6] = cAuc == 0 ? Double.NaN : sAuc / cAuc;
        r.m[7] = (double) correct / n;
        return r;
    }

    /** macro one-vs-rest AUROC only (used by the cross-validation searches) */
    static double macroAuroc(double[][] scores, int[] y, int k) {
        double s = 0;
        int cnt = 0;
        int n = y.length;
        for (int c = 0; c < k; c++) {
            int[] yb = new int[n];
            double[] sc = new double[n];
            for (int i = 0; i < n; i++) {
                yb[i] = y[i] == c ? 1 : 0;
                sc[i] = scores[i][c];
            }
            double a = Metrics.auroc(sc, yb);
            if (!Double.isNaN(a)) { s += a; cnt++; }
        }
        return cnt == 0 ? Double.NaN : s / cnt;
    }
}
