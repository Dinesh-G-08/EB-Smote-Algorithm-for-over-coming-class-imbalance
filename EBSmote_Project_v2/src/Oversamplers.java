import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.function.Supplier;

/** Result of an oversampling step: the new training set (original rows + synthetic rows). */
final class Resampled {
    final double[][] x;
    final int[] y;
    final int synMin, synMaj;

    Resampled(double[][] x, int[] y, int synMin, int synMaj) {
        this.x = x;
        this.y = y;
        this.synMin = synMin;
        this.synMaj = synMaj;
    }

    static Resampled none(double[][] x, int[] y) {
        return new Resampled(x, y, 0, 0);
    }

    /** original rows + new minority rows (label 1) + new majority rows (label 0). */
    static Resampled add(double[][] x, int[] y, List<double[]> newMin, List<double[]> newMaj) {
        int n = x.length;
        double[][] nx = new double[n + newMin.size() + newMaj.size()][];
        int[] ny = new int[nx.length];
        System.arraycopy(x, 0, nx, 0, n);
        System.arraycopy(y, 0, ny, 0, n);
        int p = n;
        for (double[] f : newMin) {
            nx[p] = f;
            ny[p++] = 1;
        }
        for (double[] f : newMaj) {
            nx[p] = f;
            ny[p++] = 0;
        }
        return new Resampled(nx, ny, newMin.size(), newMaj.size());
    }
}

/** One parameter setting of an oversampler. make() produces the resampled training set. */
final class Cand {
    final String desc;
    final Supplier<Resampled> make;

    Cand(String desc, Supplier<Resampled> make) {
        this.desc = desc;
        this.make = make;
    }
}

/**
 * An oversampling method. candidates() does the (shared, expensive) preparation once and returns
 * one Cand per parameter setting of the search grid, always in the same order, so the evaluator can
 * pick the best setting by cross-validation and apply it to the full training set.
 */
interface Oversampler {
    List<Cand> candidates(double[][] x, int[] y, long seed, EBSmote.Config cfg);
}

/** Minority / majority view of a labelled data set (label 1 = minority). */
final class Sets {
    final double[][] x;
    final int[] y;
    final double[][] min, maj;
    final int[] minIdx; // index of each minority row in x
    final int nMin, nMaj;

    private Sets(double[][] x, int[] y) {
        this.x = x;
        this.y = y;
        int c = 0;
        for (int v : y) c += v;
        nMin = c;
        nMaj = y.length - c;
        min = new double[nMin][];
        maj = new double[nMaj][];
        minIdx = new int[nMin];
        int a = 0, b = 0;
        for (int i = 0; i < y.length; i++) {
            if (y[i] == 1) {
                minIdx[a] = i;
                min[a++] = x[i];
            } else {
                maj[b++] = x[i];
            }
        }
    }

    static Sets of(double[][] x, int[] y) {
        return new Sets(x, y);
    }

    static int[] identity(int n) {
        int[] r = new int[n];
        for (int i = 0; i < n; i++) r[i] = i;
        return r;
    }
}

/** Registry of all method names. */
final class Oversamplers {

    static final List<String> MAIN = Collections.unmodifiableList(Arrays.asList(
            "none", "ros", "smote", "adasyn", "borderline1", "borderline2", "svmsmote", "tvae", "ctgan", "ebsmote"));
    /** Table VI (process) and Table VII (objects) ablations; "ebsmote" itself is the reference. */
    static final List<String> PROCESS = Collections.unmodifiableList(Arrays.asList(
            "ebsmote-select", "ebsmote-generate", "ebsmote"));
    static final List<String> OBJECTS = Collections.unmodifiableList(Arrays.asList(
            "ebsmote-minority-only", "ebsmote-majority-only", "ebsmote"));

    private Oversamplers() {
    }

    static List<String> all() {
        List<String> l = new ArrayList<>(MAIN);
        for (String m : PROCESS) if (!l.contains(m)) l.add(m);
        for (String m : OBJECTS) if (!l.contains(m)) l.add(m);
        return l;
    }

    static boolean known(String name) {
        return all().contains(name);
    }

    static Oversampler get(String name) {
        switch (name) {
            case "none": return Baselines.none();
            case "ros": return Baselines.ros();
            case "smote": return Baselines.smote();
            case "adasyn": return Baselines.adasyn();
            case "borderline1": return Baselines.borderline(false);
            case "borderline2": return Baselines.borderline(true);
            case "svmsmote": return Baselines.svmSmote();
            case "tvae": return GenerativeOversamplers.tvae();
            case "ctgan": return GenerativeOversamplers.ctgan();
            case "ebsmote":
            case "ebsmote-select":
            case "ebsmote-generate":
            case "ebsmote-minority-only":
            case "ebsmote-majority-only":
                return EBSmoteOversamplers.variant(name);
            default:
                throw new IllegalArgumentException("unknown method '" + name + "'");
        }
    }

    /** Search grid of the minority:majority ratio r after resampling (paper: {0.6,0.8,1,1.2,1.4}). */
    static double[] rGrid(EBSmote.Config cfg) {
        return cfg.osGrid.equals("off") ? new double[] { cfg.gen.r } : new double[] { 0.6, 0.8, 1.0, 1.2, 1.4 };
    }

    /** number of synthetic minority samples needed so that minority = round(r * majority). */
    static int need(double r, int nMin, int nMaj) {
        return (int) Math.max(0, Math.round(r * nMaj) - nMin);
    }
}
