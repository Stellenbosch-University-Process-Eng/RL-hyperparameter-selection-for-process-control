% function used to calculate the parameter updates for the hidden layer
% and to update all parameters of a section of the ACTOR neural network. (2023-06-12)
function [NN,Adjustments] = update_soft_active_parameters(NN,State_1,State_2,delta_Lnj,p,temporal_diff,yrnj,isSoftActive)

    % loop through the neurons in the hidden layer
    for j_hidden_bw = 1:1:NN.k_hidden
        % calculate the error to be propagated from the output layer
        e_hidden_nj(j_hidden_bw) = delta_Lnj*NN.output_layer_parameters(j_hidden_bw+1);

        %% add backward computation
        % calculate the derivatives with respect to all the
        % parameters of the hidden layer
        quadratic_term_X = ( NN.hidden_layer_parameters(2,j_hidden_bw) - State_1 )^2;  % first term of exp argument, 2022-10-25
        quadratic_term_Y = ( NN.hidden_layer_parameters(3,j_hidden_bw) - State_2 )^2;  % second term of exp argument, 2022-10-25

        exp_term_CX = exp(-1*(NN.hidden_layer_parameters(1,j_hidden_bw))^2*(quadratic_term_X + quadratic_term_Y)); % exponent term, updated 2023-06-06
        exp_term_b = exp_term_CX;  % exponent term, 2022-10-25
        dfdz_hidden_b(j_hidden_bw) = exp_term_b*( -2*NN.hidden_layer_parameters(1,j_hidden_bw)*( quadratic_term_X + quadratic_term_Y )); % + quadratic_term_Z) ); % bias gradient, (updated 2023-06-06)
    
        dfdz_hidden_CX(j_hidden_bw) = exp_term_CX*(-2*(NN.hidden_layer_parameters(1,j_hidden_bw))^2*(NN.hidden_layer_parameters(2,j_hidden_bw) - State_1)); % CX gradient, 2022-10-25
        exp_term_CY = exp_term_CX; % exponent term, 2022-10-25
        dfdz_hidden_CY(j_hidden_bw) = exp_term_CY*(-2*(NN.hidden_layer_parameters(1,j_hidden_bw))^2*(NN.hidden_layer_parameters(3,j_hidden_bw) - State_2)); % CY gradient, 2022-10-25
    
        % calculate the partial derivative of the loss with respect
        % to the parameters of the hidden node
        delta_hidden_nj_CX(1,j_hidden_bw) = e_hidden_nj(j_hidden_bw)*...
            dfdz_hidden_CX(j_hidden_bw); % partial derivative for CX, 2022-10-25
        delta_hidden_nj_CY(1,j_hidden_bw) = e_hidden_nj(j_hidden_bw)*...
            dfdz_hidden_CY(j_hidden_bw); % partial derivative for CX, 2022-10-25  
        delta_hidden_nj_b(1,j_hidden_bw) = e_hidden_nj(j_hidden_bw)*...
            dfdz_hidden_b(j_hidden_bw);  % partial derivative for b, 2022-10-25

    end % end backward pass through the hidden layer

    % update all network parameters for each new data point
    % (pattern-by-pattern mode of network training)
    % update output layer parameters
    for j_output_update = 1:1:NN.k_output
        %% One-Step Actor-Critic update rule
        outerLayerGradient = ...
            temporal_diff*delta_Lnj(j_output_update).*...
            [1;( yrnj(1:1:NN.k_hidden) )']; % vector of outer layer gradients, 2023-02-20
        dThetaLnj = +1*NN.alpha*outerLayerGradient; % calculate adjustments to layer parameters, 2023-02-20

        % update all output layer parameters
        NN.output_layer_parameters(:) = NN.output_layer_parameters(:) + ...
            dThetaLnj(:);

        % save the outer layer parameter adjustments (2023-02-20)
        Adjustments.outer_dThetas = dThetaLnj(:);

    end % end update of output parameters

    % update hidden layer parameters
    for j_hidden_update = 1:1:NN.k_hidden
        % compute adjustment to previous estimates
        dC_X_hidden_nj = ...
            +1*NN.alpha*temporal_diff*delta_hidden_nj_CX(1,j_hidden_update);    % adjustment to CX, 2022-10-25
        dC_Y_hidden_nj = ...
            +1*NN.alpha*temporal_diff*delta_hidden_nj_CY(1,j_hidden_update);    % adjustment to CY, 2022-10-25

        db_hidden_nj = ...
            +1*NN.alpha*temporal_diff*delta_hidden_nj_b(1,j_hidden_update);     % adjustment to b, 2022-10-25
    
        % update all hidden layer parameters (three parameters per
        % node)
        NN.hidden_layer_parameters(1,j_hidden_update) = ...
            NN.hidden_layer_parameters(1,j_hidden_update) + db_hidden_nj; % update bias, 2022-10-25
        NN.hidden_layer_parameters(2,j_hidden_update) = ...
            NN.hidden_layer_parameters(2,j_hidden_update) + dC_X_hidden_nj; % update CX, 2022-10-25
        NN.hidden_layer_parameters(3,j_hidden_update) = ...
            NN.hidden_layer_parameters(3,j_hidden_update) + dC_Y_hidden_nj; % update CY, 2022-10-25
        
        if j_hidden_update <= NN.k_hidden_warm % 2023-06-06
        % do not update "placeholder" parameters in the fourth row of the
        % hidden layer parameter matrix (2023-06-06)
        else % 2023-06-06
            if p.U(1) == 'Y' % SP as additional state 
                NN.hidden_layer_parameters(4,j_hidden_update) = ...
                    NN.hidden_layer_parameters(4,j_hidden_update) + dC_SP_hidden_nj; % update CSP, 2023-06-04
            end % end if statement for SP (2023-06-13)
            if p.U(2) == 'Y' % Fin as additional state
                NN.hidden_layer_parameters(5,j_hidden_update) = ...
                    NN.hidden_layer_parameters(5,j_hidden_update) + dC_Fin_hidden_nj; % update CFin, 2023-06-09
            end % end if statement for Fin (2023-06-13)
            if p.U(3) == 'Y' % H as additional state
                NN.hidden_layer_parameters(6,j_hidden_update) = ...
                    NN.hidden_layer_parameters(6,j_hidden_update) + dC_H_hidden_nj; % update CH, 2023-06-12
            end % end if statement for H (2023-06-13)
        end  % 2023-06-06

        % save the hidden layer parameter adjustments (2023-02-15)
        Adjustments.db = db_hidden_nj;
        Adjustments.dC_X = dC_X_hidden_nj;
        Adjustments.dC_Y = dC_Y_hidden_nj;

    end % end update of hidden layer parameters
end