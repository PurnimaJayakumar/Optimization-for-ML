
function [opt, cost, iters, theta_history, cost_history] = ada_delta(X, y, theta0, alpha, theta_history, lambda)

    N = length(y);
    theta = theta0;

    Ridge_Cost = @(theta) ...
        (1/(2*N))*(X*theta-y)'*(X*theta-y) ...
        + (lambda/2)*(theta(2:end)'*theta(2:end));

    Ridge_Grad = @(theta) ...
        (1/N)*X'*(X*theta-y) + lambda*[0;theta(2:end)];

    % AdaDelta parameters
    beta = 0.9;
    epsilon = 1e-8;

    % Moving averages of squared gradients and updates
    E_g2 = zeros(size(theta));
    E_delta2 = zeros(size(theta));

    maxIter = 10000;
    tol = 1e-6;

    cost_history = Ridge_Cost(theta);

    for i = 1:maxIter

        grad = Ridge_Grad(theta);

        if norm(grad) < tol
            break
        end

        % Update moving average of squared gradients
        E_g2 = beta*E_g2 + (1-beta)*(grad.^2);

        % Calculate adaptive parameter updates
        RMS_delta = sqrt(E_delta2 + epsilon);
        RMS_grad = sqrt(E_g2 + epsilon);

        delta_theta = (RMS_delta./RMS_grad).*grad;

        % Update parameters
        theta = theta - delta_theta;

        % Update moving average of squared parameter updates
        E_delta2 = beta*E_delta2 + (1-beta)*(delta_theta.^2);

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
