/** A binary classifier. Label 1 = minority (positive), 0 = majority. */
public interface Model {

    void fit(double[][] x, int[] y);

    /** Continuous score per row, higher = more likely class 1 (used for AUROC / AUPRC). */
    double[] scores(double[][] x);

    /** score > threshold() means "predict class 1". */
    double threshold();

    /** Short text with the hyper-parameters, for the result files. */
    String describe();
}
