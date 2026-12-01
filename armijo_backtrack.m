function alpha = armijo_backtrack(X, y, N, lambda, theta, grad)
Ridge_Cost = @(theta) 1/(2*N)*(X*theta-y)'*(X*theta-y) + lambda/2*theta'*theta;
c = 1e-4;
rho = 0.5;
alpha = 1;
while Ridge_Cost(theta - alpha*grad) > Ridge_Cost(theta) - c*alpha*(grad'*grad)
    alpha = rho*alpha;
end
end