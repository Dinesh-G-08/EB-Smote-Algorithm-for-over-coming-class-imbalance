import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ForkJoinPool;
public class EBSmote {

    static class Job {
        final Path file;
        final String minorityLabel; // null = auto-detect
        Job(Path file, String minorityLabel) {
            this.file = file;
            this.minorityLabel = minorityLabel;
        }
    }

    static class Config {
      
        int mAlpha = 5;
        int mBeta = 5;
        double lambda = 3.0;
        EBSmoteGenerator.Params gen = new EBSmoteGenerator.Params();
        boolean hasHeader = true;
        String defaultLabel = null;
        Path outDir = Paths.get("output");
        int threads = Runtime.getRuntime().availableProcessors();
        List<String> inputs = new ArrayList<>();
        boolean evaluate = false;
        String profile = "standard";
        int splits = 3;
        int osSeeds = 1;
        double testSize = 0.2;
        int cvFolds = 3;                  
        boolean tune = true;
        boolean scale = true;
        String osGrid = "small";          
        int osCvFolds = 3;
        List<String> osTuneClf = new ArrayList<>(Arrays.asList("dt"));
        int genSteps = 1000;              
        int maxSamples = 0;               
        int svmTuneRows = 2000;           
        int svmFitRows = 6000;            
        boolean resume = false;
        boolean reportOnly = false;
        boolean multiclass = false;      
        List<String> methodsRaw = null;
        List<String> methods = null;      
        List<String> classifiers = new ArrayList<>(Arrays.asList("dt", "svm", "ann"));
    }

    private static void usage() {
        System.out.println(String.join("\n",
                "EB-Smote  (Algorithm 1 + Algorithm 2) - multiple datasets in one run",
                "",
                "Usage:",
                "  java -cp bin EBSmote [options] <input> [<input> ...]",
                "",
                "Each <input> can be:",
                "  file.csv            a dataset (minority label = --label, or auto-detected)",
                "  file.csv:LABEL      a dataset with its own minority label, e.g. abalone.csv:1",
                "  folder/             every .csv file inside the folder",
                "  @list.txt           a text file with one input per line (# = comment)",
                "  (no input)          every .csv in ./datasets",
                "",
                "Algorithm 1 options:",
                "  --alpha <int>      m_alpha: neighbours for minority samples   (default 5)",
                "  --beta  <int>      m_beta : neighbours for majority samples   (default 5)",
                "  --lambda <num>     border threshold                           (default 3.0)",
                "Algorithm 2 options:",
                "  --r <num>          minority:majority ratio after resampling   (default 1.0 = balanced)",
                "  --expand-alpha <x> Expand_alpha, minority expand degree 0..1  (default 0.3)",
                "  --expand-beta  <x> Expand_beta,  majority expand degree 0..1  (default 0.3)",
                "  --va --wa --vb --wb <int>  neighbour counts v_alpha w_alpha v_beta w_beta (default 5 each)",
                "  --minority-only    do not generate synthetic majority samples (EB-Smote-minority)",
                "  --seed <long>      random seed, same seed = same output       (default 42)",
                "Multiclass extension (novelty of this project) - add --multiclass:",
                "  --multiclass       data sets with MORE THAN TWO classes (class label in the last column, any text/number):",
                "                     MC-EB-SMOTE border selection + expanding generation for every class (plain mode) or, with",
                "                     --evaluate, the multiclass experiment (macro metrics, methods: none ros smote adasyn",
                "                     borderline1 borderline2 svmsmote ebsmote-ovr mc-ebsmote | ablation: mc-ebsmote-select",
                "                     mc-ebsmote-minority-only | groups main, ablation, all). Use --r, --lambda, --expand-alpha/-beta.",
                "Evaluation (everything after Algorithm 2) - add --evaluate:",
                "  --evaluate         full experiment of the paper on ALL given datasets, results in combined CSV files",
                "  --profile <p>      quick (fast check) | standard (default) | paper (10x10 repetitions, full grids)",
                "  --methods <list>   comma list of: none ros smote adasyn borderline1 borderline2 svmsmote tvae ctgan",
                "                     ebsmote ebsmote-select ebsmote-generate ebsmote-minority-only ebsmote-majority-only",
                "                     or a group: main (default, the 10 methods of Table IV) | ablation | all",
                "  --classifiers <l>  comma list of: dt, svm, ann                        (default dt,svm,ann)",
                "  --splits <int>     random train/test splits                           (standard 3, paper 10)",
                "  --os-seeds <int>   oversampling seeds per split                       (standard 1, paper 10)",
                "  --os-grid <g>      off | small | paper: search of oversampler parameters by cross-validation",
                "  --os-cv-folds <n>  folds for that search                              (standard 3, paper 5)",
                "  --os-tune-clf <l>  classifiers used as proxy in that search (dt,svm,ann; standard dt)",
                "  --test-size <x>    test fraction, stratified                          (default 0.2)",
                "  --cv-folds <int>   folds of the classifier grid search                (standard 3, paper 5)",
                "  --no-tune          no classifier grid search (one default setting per classifier)",
                "  --no-scale         do not z-score the features (fitted on the training part only)",
                "  --gen-steps <int>  training mini-batches of TVAE / CTGAN              (default 1000)",
                "  --max-samples <n>  stratified subsample of datasets larger than n rows (default: use all)",
                "  --resume           continue an interrupted run (datasets already in the CSV are skipped)",
                "  --report-only      only rebuild the combined tables from the detailed CSV",
                "General options:",
                "  --label <v>        minority label for files without file.csv:LABEL",
                "                     (default: least frequent class, auto-detected)",
                "  --out <dir>        output folder                              (default ./output)",
                "  --threads <int>    CPU threads                                (default: all cores)",
                "  --svm-tune-rows N  max rows for the SVM grid search (0 = all)         (default: 2000)",
                "  --svm-fit-rows N   max rows for the final SVM fit (0 = all)           (default: 6000)",
                "  --no-header        CSVs have no header row",
                "  -h, --help         show this help",
                "",
                "Output per dataset in <out>/<dataset>/ :",
                "  border_minority.csv  border_majority.csv      (Algorithm 1)",
                "  synthetic_minority.csv  synthetic_majority.csv (Algorithm 2, new samples only)",
                "  resampled_dataset.csv   original data + synthetic samples (original labels kept)",
                "and <out>/summary.csv with one row per dataset."));
    }

    private static Config parseArgs(String[] args) {
        Config c = new Config();
        for (int i = 0; i + 1 < args.length; i++) 
            if (args[i].equals("--profile")) applyProfile(c, args[i + 1]);
        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            switch (a) {
                case "-h":
                case "--help":
                    usage();
                    System.exit(0);
                    break;
                case "--label": c.defaultLabel = need(args, ++i, a); break;
                case "--alpha": c.mAlpha = Integer.parseInt(need(args, ++i, a)); break;
                case "--beta": c.mBeta = Integer.parseInt(need(args, ++i, a)); break;
                case "--lambda": c.lambda = Double.parseDouble(need(args, ++i, a)); break;
                case "--r": c.gen.r = Double.parseDouble(need(args, ++i, a)); break;
                case "--expand-alpha": c.gen.expandA = Double.parseDouble(need(args, ++i, a)); break;
                case "--expand-beta": c.gen.expandB = Double.parseDouble(need(args, ++i, a)); break;
                case "--va": c.gen.vA = Integer.parseInt(need(args, ++i, a)); break;
                case "--wa": c.gen.wA = Integer.parseInt(need(args, ++i, a)); break;
                case "--vb": c.gen.vB = Integer.parseInt(need(args, ++i, a)); break;
                case "--wb": c.gen.wB = Integer.parseInt(need(args, ++i, a)); break;
                case "--minority-only": c.gen.generateMajority = false; break;
                case "--seed": c.gen.seed = Long.parseLong(need(args, ++i, a)); break;
                case "--out": c.outDir = Paths.get(need(args, ++i, a)); break;
                case "--threads": c.threads = Math.max(1, Integer.parseInt(need(args, ++i, a))); break;
                case "--no-header": c.hasHeader = false; break;
                case "--evaluate": c.evaluate = true; break;
                case "--profile": i++; break; // handled above
                case "--methods": c.methodsRaw = list(need(args, ++i, a)); break;
                case "--multiclass": c.multiclass = true; break;
                case "--os-grid": c.osGrid = need(args, ++i, a).toLowerCase(); break;
                case "--os-cv-folds": c.osCvFolds = Math.max(2, Integer.parseInt(need(args, ++i, a))); break;
                case "--os-tune-clf": c.osTuneClf = list(need(args, ++i, a)); break;
                case "--gen-steps": c.genSteps = Math.max(10, Integer.parseInt(need(args, ++i, a))); break;
                case "--max-samples": c.maxSamples = Math.max(0, Integer.parseInt(need(args, ++i, a))); break;
                case "--svm-tune-rows": c.svmTuneRows = Math.max(0, Integer.parseInt(need(args, ++i, a))); break;
                case "--svm-fit-rows": c.svmFitRows = Math.max(0, Integer.parseInt(need(args, ++i, a))); break;
                case "--resume": c.resume = true; break;
                case "--report-only": c.reportOnly = true; break;
                case "--classifiers": c.classifiers = list(need(args, ++i, a)); break;
                case "--splits": c.splits = Math.max(1, Integer.parseInt(need(args, ++i, a))); break;
                case "--os-seeds": c.osSeeds = Math.max(1, Integer.parseInt(need(args, ++i, a))); break;
                case "--test-size": c.testSize = Double.parseDouble(need(args, ++i, a)); break;
                case "--cv-folds": c.cvFolds = Math.max(2, Integer.parseInt(need(args, ++i, a))); break;
                case "--no-tune": c.tune = false; break;
                case "--no-scale": c.scale = false; break;
                default:
                    if (a.startsWith("--"))
                        throw new IllegalArgumentException("Unknown option: " + a + " (use --help)");
                    c.inputs.add(a);
            }
        }
        if (c.methodsRaw != null) c.methods = expandMethods(c.methodsRaw, c.multiclass);
        return c;
    }

    private static void applyProfile(Config c, String p) {
        c.profile = p.toLowerCase();
        switch (c.profile) {
            case "quick":
                c.splits = 2; c.osSeeds = 1; c.tune = false; c.osGrid = "off"; c.genSteps = 300; c.cvFolds = 3;
                break;
            case "standard":
                c.splits = 3; c.osSeeds = 1; c.tune = true; c.osGrid = "small"; c.osCvFolds = 3; c.cvFolds = 3;
                c.osTuneClf = new ArrayList<>(Arrays.asList("dt")); c.genSteps = 1000;
                break;
            case "paper":
                c.splits = 10; c.osSeeds = 10; c.tune = true; c.osGrid = "paper"; c.osCvFolds = 5; c.cvFolds = 5;
                c.osTuneClf = new ArrayList<>(Arrays.asList("dt", "svm", "ann")); c.genSteps = 3000;
                break;
            default:
                throw new IllegalArgumentException("unknown profile '" + p + "' (quick, standard, paper)");
        }
    }

    private static List<String> expandMethods(List<String> in, boolean mc) {
        List<String> out = new ArrayList<>();
        for (String m : in) {
            List<String> add;
            switch (m) {
                case "main": add = mc ? McOversamplers.MAIN : Oversamplers.MAIN; break;
                case "ablation": add = mc ? McOversamplers.ABLATION : new ArrayList<>(Arrays.asList("ebsmote-select", "ebsmote-generate",
                        "ebsmote-minority-only", "ebsmote-majority-only", "ebsmote")); break;
                case "all": add = mc ? McOversamplers.all() : Oversamplers.all(); break;
                default: add = Arrays.asList(m);
            }
            for (String x : add) if (!out.contains(x)) out.add(x);
        }
        return out;
    }

    private static List<String> list(String csv) {
        List<String> out = new ArrayList<>();
        for (String x : csv.split(","))
            if (!x.trim().isEmpty())
                out.add(x.trim().toLowerCase());
        return out;
    }

    private static String need(String[] args, int i, String opt) {
        if (i >= args.length)
            throw new IllegalArgumentException("Missing value for " + opt);
        return args[i];
    }

    private static List<Job> expandInputs(List<String> inputs, String defaultLabel) throws IOException {
        List<Job> jobs = new ArrayList<>();
        List<String> work = new ArrayList<>(inputs);
        if (work.isEmpty())
            work.add("datasets");

        for (String in : work) {
            if (in.startsWith("@")) {
                List<String> lines = new ArrayList<>();
                for (String l : Files.readAllLines(Paths.get(in.substring(1)), StandardCharsets.UTF_8)) {
                    l = l.trim();
                    if (!l.isEmpty() && !l.startsWith("#"))
                        lines.add(l);
                }
                jobs.addAll(expandInputs(lines, defaultLabel));
                continue;
            }
            Path p = Paths.get(in);
            String label = defaultLabel;
            int colon = in.lastIndexOf(':');
            if (!Files.exists(p) && colon > 1) { 
                p = Paths.get(in.substring(0, colon));
                label = in.substring(colon + 1);
            }
            if (Files.isDirectory(p)) {
                File[] files = p.toFile().listFiles((d, name) -> name.toLowerCase().endsWith(".csv"));
                if (files == null)
                    continue;
                Arrays.sort(files);
                for (File f : files)
                    jobs.add(new Job(f.toPath(), label));
            } else if (Files.isRegularFile(p)) {
                jobs.add(new Job(p, label));
            } else {
                System.err.println("WARNING: not found, skipped: " + in);
            }
        }
        return jobs;
    }

    private static String baseName(Path p) {
        String n = p.getFileName().toString();
        int dot = n.lastIndexOf('.');
        return dot > 0 ? n.substring(0, dot) : n;
    }

    private static String processDataset(Job job, Config cfg, ForkJoinPool pool, String name) throws IOException {
        String headerLine = null;
        try (BufferedReader br = Files.newBufferedReader(job.file, StandardCharsets.UTF_8)) {
            String first = br.readLine();
            if (first != null)
                headerLine = first.startsWith("\uFEFF") ? first.substring(1) : first;
        }
        List<String[]> rows = EBSmoteBorderSelector.readRows(job.file, cfg.hasHeader);
        if (rows.isEmpty())
            throw new IOException("no data rows");

        String minLabel = job.minorityLabel != null ? job.minorityLabel
                : EBSmoteBorderSelector.detectMinorityLabel(rows);
        boolean auto = job.minorityLabel == null;

        Map<String, Integer> others = new LinkedHashMap<>();
        for (String[] r : rows) {
            String l = r[r.length - 1].trim();
            if (!l.equals(minLabel))
                others.merge(l, 1, Integer::sum);
        }
        String majLabel = "0";
        int best = -1;
        for (Map.Entry<String, Integer> e : others.entrySet())
            if (e.getValue() > best) {
                best = e.getValue();
                majLabel = e.getKey();
            }

        List<double[]> minority = new ArrayList<>();
        List<double[]> majority = new ArrayList<>();
        int featureCount = rows.get(0).length - 1;
        int lineNo = cfg.hasHeader ? 1 : 0;
        for (String[] parts : rows) {
            lineNo++;
            if (parts.length - 1 != featureCount)
                throw new IOException("line " + lineNo + " has " + (parts.length - 1)
                        + " features, expected " + featureCount);
            double[] f = new double[featureCount];
            for (int i = 0; i < featureCount; i++) {
                try {
                    f[i] = Double.parseDouble(parts[i].trim());
                } catch (NumberFormatException e) {
                    throw new IOException("line " + lineNo + ", column " + (i + 1)
                            + ": non-numeric value '" + parts[i].trim() + "'");
                }
            }
            if (parts[parts.length - 1].trim().equals(minLabel))
                minority.add(f);
            else
                majority.add(f);
        }
        if (minority.isEmpty())
            throw new IOException("minority label '" + minLabel + "' not found in the last column");

        System.out.println("  Loaded " + minority.size() + " minority (label '" + minLabel
                + (auto ? "', auto-detected" : "'") + ") and " + majority.size() + " majority samples.");

        
        EBSmoteBorderSelector.BorderSelectionResult b = EBSmoteBorderSelector.selectBorderSamples(
                minority, majority, cfg.mAlpha, cfg.mBeta, cfg.lambda, pool);
        System.out.println("  [Alg 1] Border minority: " + b.borderMinority.size() + " / " + minority.size()
                + " | Border majority: " + b.borderMajority.size() + " / " + majority.size());

        EBSmoteGenerator.GenerationResult g = EBSmoteGenerator.generate(
                b.borderMinority, b.borderMajority, minority.size(), majority.size(), cfg.gen, pool);
        System.out.println("  [Alg 2] Synthetic minority: " + g.newMinority.size()
                + " | Synthetic majority: " + g.newMajority.size());
        if (!g.note.isEmpty())
            System.out.println("  NOTE: " + g.note);

        int minAfter = minority.size() + g.newMinority.size();
        int majAfter = majority.size() + g.newMajority.size();
        System.out.printf("  After resampling: minority %d, majority %d (ratio %.3f)%n",
                minAfter, majAfter, (double) minAfter / majAfter);

       
        Path dsOut = cfg.outDir.resolve(name);
        Files.createDirectories(dsOut);
        EBSmoteBorderSelector.writeCsv(b.borderMinority, dsOut.resolve("border_minority.csv"), featureCount);
        EBSmoteBorderSelector.writeCsv(b.borderMajority, dsOut.resolve("border_majority.csv"), featureCount);
        writeSynthetic(g.newMinority, "1", dsOut.resolve("synthetic_minority.csv"), featureCount);
        writeSynthetic(g.newMajority, "0", dsOut.resolve("synthetic_majority.csv"), featureCount);


        try (BufferedWriter bw = Files.newBufferedWriter(dsOut.resolve("resampled_dataset.csv"), StandardCharsets.UTF_8)) {
            if (cfg.hasHeader && headerLine != null) {
                bw.write(headerLine);
                bw.newLine();
            }
            for (String[] r : rows) {
                bw.write(String.join(",", r));
                bw.newLine();
            }
            for (double[] f : g.newMinority)
                writeRow(bw, f, minLabel);
            for (double[] f : g.newMajority)
                writeRow(bw, f, majLabel);
        }
        System.out.println("  Saved to " + dsOut);

        return String.join(",", name, minLabel, String.valueOf(minority.size()), String.valueOf(majority.size()),
                String.valueOf(b.borderMinority.size()), String.valueOf(b.borderMajority.size()),
                String.valueOf(g.newMinority.size()), String.valueOf(g.newMajority.size()),
                String.valueOf(minAfter), String.valueOf(majAfter), "OK");
    }

    private static void writeRow(BufferedWriter bw, double[] f, String label) throws IOException {
        StringBuilder sb = new StringBuilder();
        for (double v : f)
            sb.append(v).append(",");
        sb.append(label);
        bw.write(sb.toString());
        bw.newLine();
    }

    private static void writeSynthetic(List<double[]> list, String label, Path path, int featureCount)
            throws IOException {
        try (BufferedWriter bw = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            StringBuilder h = new StringBuilder();
            for (int i = 0; i < featureCount; i++)
                h.append("f").append(i).append(",");
            bw.write(h.append("label").toString());
            bw.newLine();
            for (double[] f : list)
                writeRow(bw, f, label);
        }
    }


    public static void main(String[] args) throws IOException {
        Config cfg;
        try {
            cfg = parseArgs(args);
        } catch (IllegalArgumentException e) {
            System.err.println("ERROR: " + e.getMessage());
            usage();
            System.exit(2);
            return;
        }

        if (cfg.reportOnly) {
            if (cfg.multiclass) McReports.generate(cfg); else Reports.generate(cfg);
            return;
        }
        List<Job> jobs = expandInputs(cfg.inputs, cfg.defaultLabel);
        if (jobs.isEmpty()) {
            System.err.println("No CSV datasets found. Put .csv files in ./datasets or pass them as arguments.");
            usage();
            System.exit(1);
        }

        if (cfg.multiclass) {
            if (cfg.evaluate) {
                if (cfg.methods == null) cfg.methods = new ArrayList<>(McOversamplers.MAIN);
                for (String m : cfg.methods)
                    if (!McOversamplers.known(m)) {
                        System.err.println("ERROR: unknown multiclass method '" + m + "' (see --help)");
                        System.exit(2);
                    }
                for (String c : cfg.classifiers)
                    if (!Arrays.asList("dt", "svm", "ann").contains(c)) {
                        System.err.println("ERROR: unknown classifier '" + c + "' (use dt, svm, ann)");
                        System.exit(2);
                    }
                McEvaluator.run(cfg, jobs);
            } else {
                McEvaluator.runPlain(cfg, jobs);
            }
            return;
        }
        if (cfg.evaluate) {
            if (cfg.methods == null) cfg.methods = new ArrayList<>(Oversamplers.MAIN);
            for (String m : cfg.methods)
                if (!Oversamplers.known(m)) {
                    System.err.println("ERROR: unknown method '" + m + "' (see --help)");
                    System.exit(2);
                }
            for (String c : cfg.classifiers)
                if (!Arrays.asList("dt", "svm", "ann").contains(c)) {
                    System.err.println("ERROR: unknown classifier '" + c + "' (use dt, svm, ann)");
                    System.exit(2);
                }
            for (String c : cfg.osTuneClf)
                if (!Arrays.asList("dt", "svm", "ann").contains(c)) {
                    System.err.println("ERROR: unknown --os-tune-clf '" + c + "' (use dt, svm, ann)");
                    System.exit(2);
                }
            if (!Arrays.asList("off", "small", "paper").contains(cfg.osGrid)) {
                System.err.println("ERROR: --os-grid must be off, small or paper");
                System.exit(2);
            }
            if (cfg.testSize <= 0 || cfg.testSize >= 1) {
                System.err.println("ERROR: --test-size must be between 0 and 1");
                System.exit(2);
            }
            EBSmoteEvaluator.run(cfg, jobs);
            return;
        }

        Files.createDirectories(cfg.outDir);
        System.out.println("Datasets: " + jobs.size() + " | Alg1: alpha=" + cfg.mAlpha + " beta=" + cfg.mBeta
                + " lambda=" + cfg.lambda + " | Alg2: r=" + cfg.gen.r + " expandA=" + cfg.gen.expandA
                + " expandB=" + cfg.gen.expandB + " vA/wA/vB/wB=" + cfg.gen.vA + "/" + cfg.gen.wA + "/"
                + cfg.gen.vB + "/" + cfg.gen.wB + " seed=" + cfg.gen.seed + " | threads=" + cfg.threads);

        ForkJoinPool pool = new ForkJoinPool(cfg.threads);
        List<String> summary = new ArrayList<>();
        summary.add("dataset,minority_label,minority_count,majority_count,border_minority,border_majority,"
                + "synthetic_minority,synthetic_majority,minority_after,majority_after,status");
        Map<String, Integer> used = new HashMap<>();
        int ok = 0, failed = 0;
        long t0 = System.currentTimeMillis();

        for (int k = 0; k < jobs.size(); k++) {
            Job job = jobs.get(k);
            String name = baseName(job.file);
            int seen = used.merge(name, 1, Integer::sum);
            if (seen > 1)
                name = name + "_" + seen;
            System.out.println("\n[" + (k + 1) + "/" + jobs.size() + "] " + job.file);
            long s = System.currentTimeMillis();
            try {
                summary.add(processDataset(job, cfg, pool, name));
                ok++;
                System.out.println("  Done in " + (System.currentTimeMillis() - s) / 1000.0 + " s");
            } catch (Exception e) {
                failed++; // one bad dataset must not stop the batch
                String msg = String.valueOf(e.getMessage());
                System.err.println("  FAILED: " + msg);
                summary.add(name + ",,,,,,,,,,FAILED: " + msg.replace(",", ";"));
            }
        }
        pool.shutdown();

        Files.write(cfg.outDir.resolve("summary.csv"), summary, StandardCharsets.UTF_8);
        System.out.println("\nFinished: " + ok + " succeeded, " + failed + " failed, total "
                + (System.currentTimeMillis() - t0) / 1000.0 + " s");
        System.out.println("Summary written to " + cfg.outDir.resolve("summary.csv"));
    }
}
