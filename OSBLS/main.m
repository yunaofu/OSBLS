clear; clc;

data_root = 'data';
addpath(data_root);

opts.N1 = 13;
opts.Ng = 12;
opts.N2 = 150;
opts.s  = 0.8;
opts.c  = 4;
opts.maxIter = 30;
opts.pretreatMode = 4;
opts.seed = 416;
opts.alphaLib  = 2 .^ -1;
opts.betaLib   = 2 .^ -2;
opts.lambdaLib = 2 .^ 0;

for k = 1
    files = dir(fullfile(data_root, sprintf('SUB%d_*.mat', k)));
    if isempty(files)
        error('File not found: SUB%d_*.mat (directory: %s)', k, data_root);
    end

    S   = load(fullfile(files(1).folder, files(1).name));
    fn  = fieldnames(S);
    SUB = S.(fn{1});

    best_acc = OSBLS(SUB.fea_session1, SUB.gnd_session1, SUB.fea_session3, SUB.gnd_session3, opts);

    fprintf('Subject %d: BEST_ACC = %.4f\n', k, best_acc);
end
