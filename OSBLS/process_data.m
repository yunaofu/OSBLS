function [X, X_l, Y_l, X_u, Y_u] = process_data(X_src, Y_src, X_tar, Y_tar, mode)
if nargin < 5
    mode = 1;
end

[Y_l, srcOrder] = sort(Y_src);
[Y_u, tarOrder] = sort(Y_tar);
X_l = X_src(srcOrder, :);
X_u = X_tar(tarOrder, :);

if mode == 1
    X_l = mapminmax(X_l', 0, 1)';
    X_u = mapminmax(X_u', 0, 1)';
end
X_l = X_l - mean(X_l, 1);
X_u = X_u - mean(X_u, 1);

switch mode
    case 1
        X = [X_l; X_u];
        X = X - mean(X, 1);
    case 2
        X_l = mapminmax(X_l', 0, 1)';
        X_u = mapminmax(X_u', 0, 1)';
        X = [X_l; X_u];
    case 3
        n_l = size(X_l, 1);
        X = mapminmax([X_l; X_u]', -1, 1)';
        X_l = X(1:n_l, :);
        X_u = X(n_l + 1:end, :);
    case 4
        X = [X_l; X_u];
    otherwise
        error('process_data:UnknownMode', 'Unknown preprocessing mode %d.', mode);
end

X = X';
X_l = X_l';
X_u = X_u';
end
