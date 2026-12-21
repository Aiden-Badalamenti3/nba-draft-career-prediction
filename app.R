library(shiny)
library(tidyverse)
library(xgboost)
library(randomForest)
library(FNN)


# ── Load data & models ────────────────────────────────────────────────────────

df           <- read_csv("final_data_final.csv")
saved_carly  <- readRDS("final_models.rds")
saved_nathan <- readRDS("nathan_models.rds")
saved_knn    <- readRDS("knn_model.rds")


# ──Carly's prediction functions ────────────────────────────────────

predict_draft_pick <- function(new_player_df, saved) {
  medians <- saved$feature_medians
  has_college <- any(saved$college_features %in% names(new_player_df)) &&
    any(!is.na(new_player_df[, intersect(saved$college_features, names(new_player_df))]))
  has_combine <- any(saved$combine_features %in% names(new_player_df)) &&
    any(!is.na(new_player_df[, intersect(saved$combine_features, names(new_player_df))]))

  if (has_college && has_combine) {
    model_key  <- "xgb_all";     model_used <- "College + Combine"
    features   <- saved$all_features
    confidence <- "Both college and combine inputs provided."
  } else if (has_college) {
    model_key  <- "xgb_college"; model_used <- "College Only"
    features   <- saved$college_features
    confidence <- "College inputs only."
  } else {
    model_key  <- "xgb_combine"; model_used <- "Combine Only"
    features   <- saved$combine_features
    confidence <- "Combine inputs only."
  }

  player_row <- as.data.frame(as.list(medians))
  for (col in names(new_player_df)) {
    if (col %in% names(player_row) && !is.na(new_player_df[[col]]))
      player_row[[col]] <- as.numeric(new_player_df[[col]])
  }

  X_new <- as.matrix(player_row[, features])
  raw   <- predict(saved$models[[model_key]], xgb.DMatrix(data = X_new))
  pick  <- round(max(1, min(60, raw)), 1)

  low  <- max(1,  round(pick - 7))
  high <- min(60, round(pick + 7))
  tier_label <- case_when(pick <= 14 ~ "point estimate: lottery",
                          pick <= 30 ~ "point estimate: first round",
                          TRUE       ~ "point estimate: second round")
  range_str  <- paste0("Picks ", low, "\u2013", high, " (", tier_label, ")")
  draft_tier <- case_when(pick <= 14 ~ "Lottery",
                          pick <= 30 ~ "First Round",
                          TRUE       ~ "Second Round")

  list(predicted_pick  = pick,  pick_range     = range_str,
       draft_tier      = draft_tier, model_used = model_used,
       confidence_note = confidence, pick_low   = low, pick_high = high)
}

similarity_features <- c("college_bpm","adjoe","usage_rate","player_efficiency",
                          "true_shooting_pct","assist_rate","block_rate","steal_rate",
                          "wingspan","standing_reach","max_vertical","lane_agility")

find_similar_players <- function(new_player_df, saved, n = 5) {
  active <- similarity_features[vapply(similarity_features, function(f) {
    f %in% names(new_player_df) && is.finite(new_player_df[[f]])
  }, logical(1))]
  validate(need(length(active) > 0, "Enter at least one supported similarity metric."))
  ref <- df %>%
    dplyr::select(player, pos, draft_year, draft_pick, all_of(active)) %>%
    filter(if_all(all_of(active), ~ is.finite(.x))) %>%
    distinct()
  validate(need(nrow(ref) >= 2, "Not enough historical reference records."))
  ref_matrix <- as.matrix(ref[, active, drop = FALSE])
  new_vec <- vapply(active, function(f) as.numeric(new_player_df[[f]]), numeric(1))
  col_means <- colMeans(ref_matrix)
  col_sds <- apply(ref_matrix, 2, sd)
  col_sds[!is.finite(col_sds) | col_sds == 0] <- 1
  ref_scaled <- scale(ref_matrix, center = col_means, scale = col_sds)
  new_scaled <- (new_vec - col_means) / col_sds
  distances <- sqrt(rowMeans(sweep(ref_scaled, 2, new_scaled, "-")^2))
  ref %>%
    mutate(distance = distances) %>%
    arrange(distance) %>%
    slice_head(n = n) %>%
    transmute(Player = player, Position = pos, Year = draft_year,
              `Actual Pick` = draft_pick,
              `Standardized Distance` = round(distance, 3))
}


# ── Nathan's prediction function ─────────────────────────────────────

predict_draft_tier <- function(new_player_df, saved_nathan) {
  medians     <- saved_nathan$feature_medians
  features    <- saved_nathan$college_features
  player_row  <- as.data.frame(as.list(medians))
  for (col in names(new_player_df)) {
    if (col %in% names(player_row) && !is.na(new_player_df[[col]]))
      player_row[[col]] <- as.numeric(new_player_df[[col]])
  }
  player_row_clean <- player_row[, features, drop = FALSE]
  probs     <- predict(saved_nathan$rf_model, newdata = player_row_clean, type = "prob")
  probs_vec <- as.numeric(probs[1, ]); names(probs_vec) <- colnames(probs)
  list(probabilities  = probs_vec,
       predicted_tier = names(which.max(probs_vec)),
       confidence_pct = paste0(round(max(probs_vec) * 100, 1), "%"))
}


# ── KNN Career Stat Prediction Function ──────────────────────────────────────

predict_career_stats <- function(new_player_df, saved_knn, k) {
  feature_cols <- saved_knn$feature_cols

  # Only use features the user actually provided 
  active_features <- feature_cols[
    sapply(feature_cols, function(f) {
      f %in% names(new_player_df) && !is.na(new_player_df[[f]])
    })
  ]

  
  if (length(active_features) == 0) {
    validate(need(FALSE, "Enter at least one supported career prediction metric."))
  } else {
    new_vec    <- sapply(active_features, function(f) as.numeric(new_player_df[[f]]))
    new_scaled <- (new_vec - saved_knn$feature_means[active_features]) /
                   saved_knn$feature_sds[active_features]
  }

  new_mat <- matrix(new_scaled, nrow = 1)

  # Subset training matrix to only active features for distance computation
  X_train_active <- saved_knn$X_train_scaled[, active_features, drop = FALSE]

  # Find K nearest neighbors
  neighbor_idx <- as.integer(
    FNN::knnx.index(data = X_train_active, query = new_mat, k = k)[1, ]
  )

  # Get neighbor player names and career stats
  neighbor_names <- saved_knn$player_names[neighbor_idx]
  neighbor_stats <- saved_knn$y_train[neighbor_idx, , drop = FALSE]

  predictions <- sapply(saved_knn$target_cols, function(tc) {
    vals <- as.numeric(neighbor_stats[[tc]])
    vals <- vals[!is.na(vals)]
    if (length(vals) == 0) return(c(pred = NA, sd2 = NA))
    c(pred = mean(vals), sd2 = if (length(vals) > 1) 2 * sd(vals) else 0)
  })

  list(
    neighbor_names  = neighbor_names,
    neighbor_stats  = neighbor_stats,
    predictions     = predictions,
    k_used          = k,
    features_used   = length(active_features),
    features_total  = length(feature_cols)
  )
}


# ── Input variable lists ───────────────────────────────────────────────────────

combine_vars <- c("height","weight","bmi","bf","wingspan","standing_reach",
                  "handl","handw","standing_vertical","max_vertical",
                  "lane_agility","shuttle","sprint_time","bench")

college_vars <- c("minutes_per_game","offensive_rating","usage_rate",
                  "effective_fg_pct","true_shooting_pct","offensive_reb_rate",
                  "defensive_reb_rate","assist_rate","turnover_rate",
                  "three_point_pct","block_rate","steal_rate","ftr",
                  "player_efficiency","college_bpm","obpm","dbpm",
                  "ast_tov","adjoe","drtg")


# ── Tier color helper ─────────────────────────────────────────────────────────

tier_color <- function(tier) {
  switch(tier,
         "Lottery"      = "#1a6b3c",
         "First Round"  = "#1a3f6b",
         "Second Round" = "#6b3a1a",
         "#444444")
}
tier_bg <- function(tier) {
  switch(tier,
         "Lottery"      = "#e6f4ed",
         "First Round"  = "#e6eef4",
         "Second Round" = "#f4ede6",
         "#f0f0f0")
}


# ── Results UI module ─────────────────────────────────────────────────────────

results_ui <- function(id, show_nathan = TRUE) {
  ns <- NS(id)
  tagList(

    # ── Draft Prediction Banner ───────────────────────────────
    div(class = "section-banner draft-banner",
        div(
          div(class = "section-banner-title", "Draft Position Prediction"),
          div(class = "section-banner-sub",
              "Statistical models predicting where this prospect will be selected in the NBA Draft")
        )
    ),
    br(),

    # ── Section 1: Carly ───────────────────────────
    div(class = "result-section",
        h4("Predicted Draft Pick  \u2014  XGBoost Model"),

        uiOutput(ns("pick_banner")),
        br(),

        fluidRow(
          column(7,
                 h4("Illustrative Pick Range (±7 picks)"),
                 plotOutput(ns("pick_range_plot"), height = "180px")
          ),
          column(5,
                 h4("Feature Importance"),
                 plotOutput(ns("importance_plot"), height = "180px")
          )
        ),
        br(),
        h4("Most Similar Historical Players"),
        p("Lower standardized distance means a closer match on supplied similarity features. Only historical players with observed values for every supplied similarity feature are eligible."),
        tableOutput(ns("similar_table"))
    ),

    # ── Section 2: Nathan ───────
    if (show_nathan) {
      tagList(
        br(),
        div(class = "result-section",
            h4("Draft Tier Probabilities  \u2014  Random Forest Model"),
            uiOutput(ns("tier_banner")),
            br(),
            h4("Probability by Draft Tier"),
            plotOutput(ns("tier_prob_plot"), height = "320px"),
            br(),
            p(style = "font-size:12px; color:#888;",
              paste0("Model OOB accuracy: ",
                     round(saved_nathan$rf_oob_accuracy * 100, 1), "% (out-of-bag estimate). ",
                     "Uses college stats only via Random Forest (500 trees)."))
        )
      )
    },

    # ── Career Prediction Banner ───────────────────────────────
    div(class = "section-banner career-banner",
        div(
          div(class = "section-banner-title", "Professional Career Prediction"),
          div(class = "section-banner-sub",
              "KNN regression estimating NBA career statistics based on the most similar historical prospects")
        )
    ),
    br(),

    # ── Section 3: Career Stat Prediction ──────────────────────────────
    br(),
    div(class = "result-section",
        h4("Predicted Career Statistics  \u2014  KNN Regression"),

        fluidRow(
          column(12,
            radioButtons(ns("k_choice"), "Number of Neighbors (K):",
              choiceNames = list(
                HTML("<strong>Precise</strong> &nbsp; K=7 &nbsp;
                      <span style='color:#888; font-size:12px;'>
                      Closest matches, most specific to your inputs</span>"),
                HTML("<strong>Balanced</strong> &nbsp; K=12 &nbsp;
                      <span style='color:#888; font-size:12px;'>
                      Intermediate neighborhood size</span>"),
                HTML("<strong>Stable</strong> &nbsp; K=18 &nbsp;
                      <span style='color:#888; font-size:12px;'>
                      Larger neighborhood, smoother prediction</span>")
              ),
              choiceValues = list("7", "12", "18"),
              selected = "18",
              inline = FALSE
            )
          )
        ),

        br(),
        h4("Predicted Career Stats with Range"),
        p(style = "font-size:12px; color:#888; margin-top:-8px;",
          "Prediction = average of K most similar historical players. ",
          "Spread = ±2 neighbor standard deviations, not a calibrated prediction interval. ",
          "Distance computed using only the stats you provided."),
        tableOutput(ns("knn_pred_table")),

        br(),
        h4("Your K Nearest Neighbor Players"),
        p(style = "font-size:12px; color:#888; margin-top:-8px;",
          "These are the most similar historical players used to generate the prediction above."),
        div(style = "overflow-x: auto;",
            tableOutput(ns("knn_neighbor_table")))
    )
  )
}


# ── Results server module ─────────────────────────────────────────────────────

results_server <- function(id, new_row_r, model_type, show_nathan = TRUE) {
  # model_type: "college", "combine", or "both"
  moduleServer(id, function(input, output, session) {
    tab_row <- reactive({
      req(new_row_r())
      row <- new_row_r()
      if (model_type == "combine") {
        row[, intersect(college_vars, names(row))] <- NA
      } else if (model_type == "college") {
        row[, intersect(combine_vars, names(row))] <- NA
      }
      row
    })
    carly_result <- reactive({
      req(tab_row())
      predict_draft_pick(tab_row(), saved_carly)
    })
    output$pick_banner <- renderUI({
      res  <- carly_result()
      col  <- tier_color(res$draft_tier)
      bg   <- tier_bg(res$draft_tier)
      div(style = paste0("background:", bg, "; border-radius:8px; padding:16px 20px;",
                         "display:flex; align-items:center; gap:24px;",
                         "border-left: 5px solid ", col, ";"),
          div(style = paste0("font-size:42px; font-weight:700; color:", col, ";"),
              paste0("#", res$predicted_pick)),
          div(
            div(style = paste0("font-size:16px; font-weight:600; color:", col, ";"),
                res$draft_tier),
            div(style = "font-size:14px; color:#444; margin-top:4px;",
                res$pick_range),
            div(style = "font-size:12px; color:#888; margin-top:4px;",
                paste0("Model: ", res$model_used, "  |  ", res$confidence_note))
          )
      )
    })

    output$pick_range_plot <- renderPlot({
      res       <- carly_result()
      pick      <- as.numeric(res$predicted_pick)
      pick_low  <- as.numeric(res$pick_low)
      pick_high <- as.numeric(res$pick_high)
      col       <- tier_color(res$draft_tier)

      par(mar = c(3, 0, 2, 0))
      plot(NULL, xlim = c(0, 62), ylim = c(0, 1),
           xlab = "", ylab = "", xaxt = "n", yaxt = "n", bty = "n")

      rect(1, 0.3, 60, 0.7, col = "#e8e8e8", border = NA)
      rect(1,  0.3, 14, 0.7, col = "#d4edda", border = NA)
      rect(15, 0.3, 30, 0.7, col = "#d0e4f7", border = NA)
      rect(31, 0.3, 60, 0.7, col = "#fde8d8", border = NA)
      rect(pick_low, 0.25, pick_high, 0.75,
           col = adjustcolor(col, alpha.f = 0.25), border = NA)
      segments(pick, 0.15, pick, 0.85, col = col, lwd = 3)
      text(pick, 0.93, labels = paste0("Pick ", pick),
           col = col, font = 2, cex = 0.85, adj = 0.5)
      text(7.5,  0.05, "Lottery",      col = "#555", cex = 0.75)
      text(22.5, 0.05, "First Round",  col = "#555", cex = 0.75)
      text(45.5, 0.05, "Second Round", col = "#555", cex = 0.75)
      # X axis
      axis(1, at = c(1, 14, 30, 60), labels = c("1", "14", "30", "60"),
           tick = TRUE, col = "#aaa", col.axis = "#666", cex.axis = 0.8)
    })

    # ── Carly: feature importance ─────────────────────────────────────────────
    local_model_type <- as.character(model_type)
    model_key_importance <- if (local_model_type == "combine") "xgb_combine" else
                            if (local_model_type == "college") "xgb_college" else "xgb_all"
    feature_names_importance <- if (local_model_type == "combine") saved_carly$combine_features else
                                if (local_model_type == "college") saved_carly$college_features else
                                saved_carly$all_features

    output$importance_plot <- renderPlot({
      xgb_model <- saved_carly$models[[model_key_importance]]
      imp <- xgb.importance(feature_names = feature_names_importance, model = xgb_model)
      top <- as.data.frame(head(imp, 8))
      top$Feature <- gsub("_", " ", as.character(top$Feature))
      top$Gain    <- as.numeric(top$Gain)
      top <- top[order(top$Gain), ]

      par(mar = c(3, 7, 1, 1))
      bp <- barplot(top$Gain, horiz = TRUE, names.arg = top$Feature,
                    col = "#CFB87C", border = NA, las = 1,
                    cex.names = 0.75, xlab = "Gain",
                    xlim = c(0, max(top$Gain) * 1.15))
    })

    # ── Carly: similar players table ──────────────────────────────────────────
    output$similar_table <- renderTable({
      find_similar_players(tab_row(), saved_carly, n = 5)
    }, striped = TRUE, hover = TRUE, bordered = FALSE)

    # ── Nathan: tier classification ───────────────────────
    if (show_nathan) {

      nathan_result <- reactive({
        req(new_row_r())
        predict_draft_tier(new_row_r(), saved_nathan)
      })

      output$tier_banner <- renderUI({
        res <- nathan_result()
        col <- tier_color(gsub(" \\(.*\\)", "", res$predicted_tier))
        bg  <- tier_bg(gsub(" \\(.*\\)", "", res$predicted_tier))
        div(style = paste0("background:", bg, "; border-radius:8px; padding:14px 18px;",
                           "display:flex; align-items:center; gap:20px;",
                           "border-left: 5px solid ", col, ";"),
            div(style = paste0("font-size:22px; font-weight:700; color:", col, ";"),
                res$predicted_tier),
            div(style = "font-size:14px; color:#555;",
                paste0("Model vote share: ", res$confidence_pct))
        )
      })

      output$tier_prob_plot <- renderPlot({
        res   <- nathan_result()
        probs <- res$probabilities
        plot_df <- data.frame(
          Tier  = names(probs),
          Prob  = as.numeric(probs) * 100
        )
        # Consistent tier order
        plot_df$Tier <- factor(plot_df$Tier,
                               levels = c("Lottery (1-14)",
                                          "First Round (15-30)",
                                          "Second Round (31-60)"))
        bar_colors <- c("Lottery (1-14)"       = "#1a6b3c",
                        "First Round (15-30)"  = "#1a3f6b",
                        "Second Round (31-60)" = "#6b3a1a")

        ggplot(plot_df, aes(x = Tier, y = Prob, fill = Tier)) +
          geom_col(width = 0.55, show.legend = FALSE) +
          geom_text(aes(label = paste0(round(Prob, 1), "%")),
                    vjust = -0.5, fontface = "bold", size = 5) +
          scale_fill_manual(values = bar_colors) +
          scale_y_continuous(limits = c(0, 100), labels = function(x) paste0(x, "%")) +
          labs(x = NULL, y = "Probability") +
          theme_minimal(base_size = 13) +
          theme(panel.grid.major.x = element_blank(),
                axis.text.x = element_text(size = 12))
      }, bg = "transparent")
    }

    # ── KNN: career stat prediction ───────────────────────────────────────────

    knn_result <- reactive({
      req(tab_row())
      k <- as.integer(input$k_choice)
      req(!is.na(k))
      predict_career_stats(tab_row(), saved_knn, k)
    })

    output$knn_pred_table <- renderTable({
      res   <- knn_result()
      preds <- res$predictions

      data.frame(
        Statistic = saved_knn$target_labels,
        Predicted = ifelse(
          is.na(preds["pred", ]), "N/A",
          sprintf("%.2f", as.numeric(preds["pred", ]))
        ),
        `Neighbor Mean ± 2 SD` = ifelse(
          is.na(preds["sd2", ]) | is.na(preds["pred", ]), "N/A",
          paste0(
            sprintf("%.2f", as.numeric(preds["pred", ])),
            " ± ",
            sprintf("%.2f", as.numeric(preds["sd2", ]))
          )
        ),
        stringsAsFactors = FALSE,
        check.names = FALSE
      )
    }, striped = TRUE, hover = TRUE, bordered = FALSE)

    output$knn_neighbor_table <- renderTable({
      res     <- knn_result()
      nb      <- as.data.frame(res$neighbor_stats)
      nb_disp <- data.frame(Player = res$neighbor_names, stringsAsFactors = FALSE)
      for (ti in seq_along(saved_knn$target_cols)) {
        tc  <- saved_knn$target_cols[ti]
        lbl <- saved_knn$target_labels[ti]
        vals <- nb[[tc]]
        nb_disp[[lbl]] <- ifelse(is.na(vals), "N/A", sprintf("%.2f", as.numeric(vals)))
      }
      nb_disp
    }, striped = TRUE, hover = TRUE, bordered = FALSE)

  })
}


# ── UI ────────────────────────────────────────────────────────────────────────

ui <- fluidPage(
  titlePanel("NBA Draft Prediction \u2014 Men's Basketball"),

  tags$style(HTML("
    body { background-color: #FFFFFF; }

    .container-fluid h2 {
      background-color: #1C1C1C;
      color: #CFB87C;
      padding: 14px 20px;
      margin: -15px -15px 20px -15px;
      font-weight: 600;
      letter-spacing: 0.03em;
    }

    .nav-tabs > li > a {
      background-color: #1C1C1C;
      color: #CFB87C !important;
      border-radius: 0;
      font-weight: 500;
    }
    .nav-tabs > li.active > a,
    .nav-tabs > li.active > a:focus,
    .nav-tabs > li.active > a:hover {
      background-color: #CFB87C !important;
      color: #1C1C1C !important;
      font-weight: 600;
    }
    .nav-tabs > li > a:hover {
      background-color: #CFB87C !important;
      color: #1C1C1C !important;
    }

    h4 {
      color: #1C1C1C;
      border-bottom: 2px solid #CFB87C;
      padding-bottom: 4px;
      margin-bottom: 12px;
    }

    .nav-hint {
      background: #E1F5EE;
      border-radius: 8px;
      padding: 12px 16px;
      margin-top: 16px;
      font-size: 14px;
      color: #085041;
      border-left: 4px solid #CFB87C;
    }
    .nav-hint strong { color: #0F6E56; }

    .input-section {
      background: #f9f9f9;
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 16px;
      border: 0.5px solid #e0e0e0;
      border-top: 3px solid #CFB87C;
    }

    .result-section {
      background: #fafafa;
      border-radius: 8px;
      padding: 18px 20px;
      margin-bottom: 20px;
      border: 1px solid #e8e8e8;
      border-top: 3px solid #CFB87C;
    }

    .section-banner {
      display: flex;
      align-items: center;
      gap: 16px;
      border-radius: 10px;
      padding: 16px 22px;
      margin-bottom: 16px;
      margin-top: 8px;
    }
    .draft-banner {
      background: linear-gradient(135deg, #1C1C1C 0%, #2e2e2e 100%);
      border-left: 6px solid #CFB87C;
    }
    .career-banner {
      background: linear-gradient(135deg, #1a3f6b 0%, #1e4d82 100%);
      border-left: 6px solid #CFB87C;
    }
    .section-banner-icon {
      font-size: 36px;
      line-height: 1;
    }
    .section-banner-title {
      font-size: 20px;
      font-weight: 700;
      color: #CFB87C;
      letter-spacing: 0.03em;
    }
    .section-banner-sub {
      font-size: 13px;
      color: #ccc;
      margin-top: 3px;
    }
  ")),

  tabsetPanel(id = "main_tabs",

    # ── PAGE 1: Input ──────────────────────────────────────────────────────────
    tabPanel("1 \u2014 Enter Your Stats",
      br(),
      p(style = "color:#666; font-size:14px;",
        "Fill in whatever stats you have. Leave unknowns blank.
         The app will tell you which results page to visit based on what you entered."),
      br(),

      # Combine inputs
      div(class = "input-section",
        h4("Combine Metrics"),
        fluidRow(
          column(3, numericInput("height",          "Height (in)",            value = NA, step = 0.1)),
          column(3, numericInput("weight",          "Weight (lbs)",           value = NA, step = 0.1)),
          column(3, numericInput("wingspan",        "Wingspan (in)",          value = NA, step = 0.1)),
          column(3, numericInput("standing_reach",  "Standing reach (in)",    value = NA, step = 0.1))
        ),
        fluidRow(
          column(3, numericInput("bmi",             "BMI",                    value = NA, step = 0.1)),
          column(3, numericInput("bf",              "Body fat %",             value = NA, step = 0.1)),
          column(3, numericInput("handl",           "Hand length (in)",       value = NA, step = 0.1)),
          column(3, numericInput("handw",           "Hand width (in)",        value = NA, step = 0.1))
        ),
        fluidRow(
          column(3, numericInput("standing_vertical","Standing vertical (in)", value = NA, step = 0.1)),
          column(3, numericInput("max_vertical",    "Max vertical (in)",      value = NA, step = 0.1)),
          column(3, numericInput("lane_agility",    "Lane agility (sec)",     value = NA, step = 0.01)),
          column(3, numericInput("sprint_time",     "Sprint time (sec)",      value = NA, step = 0.01))
        ),
      ),

      # College inputs
      div(class = "input-section",
        h4("College Stats"),
        p("Enter minutes per 40-minute game (converted approximately to minutes percentage). Enter shooting percentages as whole percentages, e.g. 36 for 36%. PORPAG is points over replacement per adjusted game, not NBA PER."),
        fluidRow(
          column(3, numericInput("minutes_per_game",   "Minutes/game (0–40)",       value = NA, min = 0, max = 40, step = 0.1)),
          column(3, numericInput("offensive_rating",   "Offensive rating",   value = NA, step = 0.1)),
          column(3, numericInput("usage_rate",         "Usage rate",         value = NA, step = 0.1)),
          column(3, numericInput("effective_fg_pct",   "eFG% (0–100+)",               value = NA, step = 0.001))
        ),
        fluidRow(
          column(3, numericInput("true_shooting_pct",  "TS% (0–100+)",                value = NA, step = 0.001)),
          column(3, numericInput("offensive_reb_rate", "Off reb rate",       value = NA, step = 0.1)),
          column(3, numericInput("defensive_reb_rate", "Def reb rate",       value = NA, step = 0.1)),
          column(3, numericInput("assist_rate",        "Assist rate",        value = NA, step = 0.1))
        ),
        fluidRow(
          column(3, numericInput("turnover_rate",      "Turnover rate",      value = NA, step = 0.1)),
          column(3, numericInput("three_point_pct",    "3PT% (0–100)",               value = NA, min = 0, max = 100, step = 0.1)),
          column(3, numericInput("block_rate",         "Block rate",         value = NA, step = 0.1)),
          column(3, numericInput("steal_rate",         "Steal rate",         value = NA, step = 0.1))
        ),
        fluidRow(
          column(3, numericInput("player_efficiency",  "PORPAG (points over replacement)",  value = NA, step = 0.1)),
          column(3, numericInput("college_bpm",        "College BPM",        value = NA, step = 0.1)),
          column(3, numericInput("obpm",               "Off BPM",            value = NA, step = 0.1)),
          column(3, numericInput("dbpm",               "Def BPM",            value = NA, step = 0.1))
        ),
        fluidRow(
          column(3, numericInput("ast_tov",            "AST/TOV",            value = NA, step = 0.1)),
          column(3, numericInput("adjoe",              "Adj offensive eff",  value = NA, step = 0.1)),
          column(3, numericInput("drtg",               "Def rating",         value = NA, step = 0.1)),
          column(3, numericInput("ftr",                "FT rate (×100)",            value = NA, step = 0.001))
        )
      ),

      uiOutput("routing_hint"),
      p("Historical career statistics reflect the source dataset snapshot, not current NBA totals or necessarily completed careers.")
    ),

    # ── PAGE 2: Combine only ───────────────────────────────────────────────────
    tabPanel("2 \u2014 Combine Only Results",
      br(),
      results_ui("combine_only", show_nathan = FALSE)
    ),

    # ── PAGE 3: College only ───────────────────────────────────────────────────
    tabPanel("3 \u2014 College Only Results",
      br(),
      results_ui("college_only", show_nathan = TRUE)
    ),

    # ── PAGE 4: Combine + College ──────────────────────────────────────────────
    tabPanel("4 \u2014 Combined Results",
      br(),
      results_ui("both", show_nathan = TRUE)
    )
  )
)


# ── Server ────────────────────────────────────────────────────────────────────

server <- function(input, output, session) {

  # Build new_row reactive from all inputs
  new_row <- reactive({
    vals <- c(combine_vars, college_vars)
    row  <- setNames(
      lapply(vals, function(v) {
        x <- input[[v]]
        if (is.null(x) || is.na(x)) NA_real_ else as.numeric(x)
      }),
      vals
    )
    limits <- list(minutes_per_game = c(0, 40), three_point_pct = c(0, 100),
                   effective_fg_pct = c(0, 150), true_shooting_pct = c(0, 150),
                   player_efficiency = c(-7, 9), bf = c(0, 100))
    for (v in names(limits)) {
      x <- row[[v]]
      validate(need(is.na(x) || (is.finite(x) && x >= limits[[v]][1] && x <= limits[[v]][2]),
                    paste(v, "must be between", limits[[v]][1], "and", limits[[v]][2])))
    }
    row$minutes_per_game <- row$minutes_per_game * 2.5
    row$three_point_pct <- row$three_point_pct / 100
    as.data.frame(row)
  })

  # Detect which field groups are filled
  has_combine <- reactive({
    r      <- new_row()
    filled <- combine_vars[!is.na(r[combine_vars])]
    length(filled) >= 3
  })

  has_college <- reactive({
    r      <- new_row()
    filled <- college_vars[!is.na(r[college_vars])]
    length(filled) >= 3
  })

  # Routing hint on page 1
  output$routing_hint <- renderUI({
    hc <- has_combine(); hl <- has_college()
    if (!hc && !hl) {
      div(class = "nav-hint",
          "Fill in at least 3 fields in either section above to get a recommendation.")
    } else if (hc && hl) {
      div(class = "nav-hint",
          "You have both combine and college data \u2014 head to ",
          strong("Page 4 \u2014 Combined Results"), " for the most complete prediction.",
          br(), "You can also check ", strong("Page 2"), " (combine only) or ",
          strong("Page 3"), " (college only) to compare.")
    } else if (hc) {
      div(class = "nav-hint",
          "Combine data detected \u2014 head to ", strong("Page 2 \u2014 Combine Only Results"), ".",
          br(), "Add college stats to unlock ", strong("Page 4 \u2014 Combined Results"), ".")
    } else {
      div(class = "nav-hint",
          "College stats detected \u2014 head to ", strong("Page 3 \u2014 College Only Results"), ".",
          br(), "Add combine metrics to unlock ", strong("Page 4 \u2014 Combined Results"), ".")
    }
  })

  # Reactive row subsets — each tab only activates when enough data is present
  combine_row <- reactive({
    r <- new_row(); req(length(combine_vars[!is.na(r[combine_vars])]) >= 3); r
  })

  college_row <- reactive({
    r <- new_row(); req(length(college_vars[!is.na(r[college_vars])]) >= 3); r
  })

  both_row <- reactive({
    r  <- new_row()
    req(length(combine_vars[!is.na(r[combine_vars])]) >= 3,
        length(college_vars[!is.na(r[college_vars])]) >= 3)
    r
  })

  # Wire up results modules
  results_server("combine_only", combine_row, model_type = "combine", show_nathan = FALSE)
  results_server("college_only", college_row, model_type = "college", show_nathan = TRUE)
  results_server("both",         both_row,    model_type = "both",    show_nathan = TRUE)
}

shinyApp(ui, server)
