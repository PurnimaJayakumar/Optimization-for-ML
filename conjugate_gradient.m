function [opt, cost, iters, theta_history, cost_history] = conjugate_gradient(X, y, theta0, theta_history, lambda)

Ridge_Cost = @(X,y,N,lambda,theta) ...
    1/(2*N)*(X*theta-y)'*(X*theta-y) ...
    + lambda/2*(theta(2:end)'*theta(2:end));

H = @(X,y,N,lambda,theta) ...
    1/N*X'*X + lambda*diag([0;ones(size(X,2)-1,1)]);

Ridge_Grad = @(X,y,N,lambda,theta) ...
    1/N*X'*(X*theta-y) + lambda*[0;theta(2:end)];

N = length(y);
theta = theta0;

hessian = H(X,y,N,lambda,theta);
grad = Ridge_Grad(X,y,N,lambda,theta);

r = -grad;
d = r;

cost_history = Ridge_Cost(X,y,N,lambda,theta);

for i = 1:10000

    if norm(grad) < 1e-6
        break
    end

    alpha = (r'*r)/(d'*hessian*d);

    theta = theta + alpha*d;

    grad_new = Ridge_Grad(X,y,N,lambda,theta);
    r_new = -grad_new;

    beta = (r_new'*r_new)/(r'*r);
    d = r_new + beta*d;

    r = r_new;
    grad = grad_new;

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