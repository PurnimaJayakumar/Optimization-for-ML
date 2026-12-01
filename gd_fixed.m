function [opt, cost, iters, theta_history, cost_history] = gd_fixed(X, y, theta0, alpha, theta_history, lambda)

Ridge_Cost = @(X, y, N, lambda, theta) ...
    1/(2*N)*(X*theta-y)'*(X*theta-y) + lambda/2*(theta(2:end)'*theta(2:end));

Ridge_Grad = @(X, y, N, lambda, theta) ...
    1/N*X'*(X*theta-y) + lambda*[0; theta(2:end)];

N = length(y);
theta = theta0;

cost_history = Ridge_Cost(X,y,N,lambda,theta);

for i = 1:10000

    grad = Ridge_Grad(X,y,N,lambda,theta);

    if norm(grad) < 1e-6
        break
    end

    theta = theta - alpha*grad;

    theta_history(:,end+1) = theta;
    cost_history(end+1) = Ridge_Cost(X,y,N,lambda,theta);

    % Check cost reduction over the past 100 iterations
    if length(cost_history) >= 101
        cost_reduction = cost_history(end-100) - cost_history(end);

        if cost_reduction < 1
            break
        end
    end

end

opt = theta;
cost = Ridge_Cost(X,y,N,lambda,theta);
iters = i;

end