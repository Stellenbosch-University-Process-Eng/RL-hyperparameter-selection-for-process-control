% backpropagation function for actor
function [NN,temporal_diff,Adjustments,p,State_2] = TD_0(NN,State_1,State_2,State_3,nxtState_1,nxtState_2,nxtState_3,p,R,currentTimeStamp,actor) 

    [temporal_diff,yrnj,p,State_2] = calculateTemporalDiff(NN,p,State_1,State_2,State_3,nxtState_1,nxtState_2,nxtState_3,R,currentTimeStamp,actor); % calculate the current temporal difference error 

    % BACKWARD PASS BEGIN
    % loop though the neurons in the output layer
    for j_output_bw = 1:1:NN.k_output
        %% add backward computation
        % calculate the derivative of the activation function
        % evaluated at the output of the linear combiner of the
        % final network layer
        if NN.activation_type == 1

            dfdz_outer_mu_z = NN.linearActM;    % linear activation function

        elseif NN.activation_type == 2

            dfdz_outer_mu_z = NN.a*(1/(1+exp(-1*NN.a*z_rnj_outer(j_output_bw))))*(1 - (1/(1+exp(-1*NN.a*z_rnj_outer(j_output_bw)))));

        else
            dfdz_outer_mu_z = NN.linearActM; % set default as linear activation
        end % end calculation of output node derivative

        %% NOTE: Standard deviation squared purposefully not included in denominator
        % calculate the partial derivative of the loss with respect
        % to zLnj for the last network layer (L)
        delta_Lnj = 1*dfdz_outer_mu_z; % temporal difference error included at update step (2023-05-24)

    end % end backward pass through output layer
    
    p.U = 'YNN'; % indicate that a third observed state needs to be used during backpropagation
    [NN,Adjustments] = update_critic_parameters(NN,...
        State_1,State_2,State_3,delta_Lnj,p,...
        temporal_diff,yrnj,0); % calculate hidden layer gradients and update all parameters of the RBFNN 

end % end backpropagation function