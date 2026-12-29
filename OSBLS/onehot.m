function Y = onehot(labels, numClasses)
labels = labels(:);
n = numel(labels);
Y = zeros(n, numClasses);
Y(sub2ind(size(Y), (1:n)', labels)) = 1;
end
