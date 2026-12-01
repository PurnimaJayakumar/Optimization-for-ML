
function [opt, cost, iters, theta_history, cost_history] = rmsprop(X, y, theta0, alpha, theta_history, lambda)

    N = length(y);
    theta = theta0;

    Ridge_Cost = @(theta) ...
        (1/(2*N))*(X*theta-y)'*(X*theta-y) ...
        + (lambda/2)*(theta(2:end)'*theta(2:end));

    Ridge_Grad = @(theta) ...
        (1/N)*X'*(X*theta-y) + lambda*[0;theta(2:end)];

    % RMSProp parameters
    beta = 0.9;
    epsilon = 1e-8;

    % Exponential moving average of squared gradients
    G = zeros(size(theta));

    maxIter = 10000;
    tol = 1e-6;

    cost_history = Ridge_Cost(theta);

    for i = 1:maxIter

        grad = Ridge_Grad(theta);

        if norm(grad) < tol
            break
        end

        % Update moving average of squared gradients
        G = beta*G + (1-beta)*(grad.^2);

        % Update parameters
        theta = theta - alpha*grad./(sqrt(G) + epsilon);

        theta_history(:,end+1) = theta;
        cost_history(end+1) = Ridge_Cost(theta);

        % Check cost reduction over the past 100 iterations
        if length(cost_history) >= 101
            cost_reduction = cost_history(end-100) - cost_history(end);

            if cost_reduction < 1
                break
            end
        end

    end

    opt = theta;
    cost = Ridge_Cost(theta);
    iters = size(theta_history,2)-1;

end
