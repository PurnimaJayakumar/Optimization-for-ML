function [opt, cost, iters, theta_history, cost_history] = gd_armijobacktrack(X, y, theta0, theta_history, lambda)

N = length(y);
Ridge_Cost=@(X, y, N, lambda, theta) 1/(2*N)*(X*theta-y)'*(X*theta-y)+lambda/2*(theta(2:end)'*theta(2:end));
H=@(X, y, N, lambda, theta) 1/N*X'*X+lambda*eye(size(X'*X));
Ridge_Grad=@(X, y, N, lambda, theta) 1/N*X'*(X*theta-y)+lambda*[0; theta(2:end)];

theta = theta0;
cost_history = Ridge_Cost(X,y,N,lambda,theta);

for i = 1:10000
    grad = Ridge_Grad(X,y,N,lambda,theta);
    if norm(grad) < 1e-6
        break
    end
    alpha = armijo_backtrack(X, y, N, lambda, theta, grad);
    theta = theta - alpha*grad;
    theta_history(:,end+1) = theta;
    cost_history(end+1) = Ridge_Cost(X,y,N,lambda,theta);
end

opt = theta;
cost = Ridge_Cost(X,y,N,lambda,theta);
iters = i;

end