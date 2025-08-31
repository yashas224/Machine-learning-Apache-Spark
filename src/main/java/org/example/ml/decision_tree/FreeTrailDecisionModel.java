package org.example.ml.decision_tree;

import org.apache.log4j.Level;
import org.apache.log4j.Logger;
import org.apache.spark.ml.classification.DecisionTreeClassificationModel;
import org.apache.spark.ml.classification.DecisionTreeClassifier;
import org.apache.spark.ml.classification.RandomForestClassificationModel;
import org.apache.spark.ml.classification.RandomForestClassifier;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.ml.feature.IndexToString;
import org.apache.spark.ml.feature.StringIndexer;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.regression.DecisionTreeRegressionModel;
import org.apache.spark.ml.regression.DecisionTreeRegressor;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.api.java.UDF1;
import org.apache.spark.sql.types.DataTypes;

import java.util.Arrays;
import java.util.List;

import static org.apache.spark.sql.functions.*;

/*
Decision tree ML model  for freeTrialsFile.csv file
To decide if the students will pay for the course or not

 */
public class FreeTrailDecisionModel {
  public static UDF1<String, String> countryGrouping = new UDF1<String, String>() {

    @Override
    public String call(String country) throws Exception {
      List<String> topCountries = Arrays.asList(new String[]{"GB", "US", "IN", "UNKNOWN"});
      List<String> europeanCountries = Arrays.asList(new String[]{"BE", "BG", "CZ", "DK", "DE", "EE", "IE", "EL", "ES", "FR", "HR", "IT", "CY", "LV", "LT", "LU", "HU", "MT", "NL", "AT", "PL", "PT", "RO", "SI", "SK", "FI", "SE", "CH", "IS", "NO", "LI", "EU"});

      if(topCountries.contains(country)) return country;
      if(europeanCountries.contains(country)) return "EUROPE";
      else return "OTHER";
    }
  };

  public static void main(String[] args) {
    Logger.getLogger("org.apache").setLevel(Level.WARN);
    SparkSession spark = SparkSession
       .builder()
       .appName("StudentModel")
       .master("local[*]")
       .getOrCreate();

    spark.udf().register("getCountryGroup", countryGrouping, DataTypes.StringType);

    Dataset<Row> ds = spark.read().option("header", true).option("inferSchema", "true")
       .csv("src/main/resources/freeTrialsFile.csv");

    ds = ds.withColumn("country", callUDF("getCountryGroup", col("country")))
       .withColumn("label", when(col("payments_made").geq(1), 1).otherwise(0));

    ds = new StringIndexer().setInputCol("country").setOutputCol("countryIndex").fit(ds).transform(ds);

    new IndexToString().setInputCol("countryIndex").setOutputCol("value").transform(ds.select("countryIndex").distinct()).show();

//    --------------------------------------------------------------------------------------------------------
    VectorAssembler vectorAssembler = new VectorAssembler()
       .setInputCols(new String[]{"countryIndex", "rebill_period", "chapter_access_count", "seconds_watched"})
       .setOutputCol("features");
    ds = vectorAssembler.transform(ds).select("label", "features");

    //    --------------------------------------------------------------------------------------------------------

    Dataset<Row>[] randomSplit = ds.randomSplit(new double[]{0.8, 0.2});

    Dataset<Row> trainingData = randomSplit[0];
    Dataset<Row> holdOutData = randomSplit[1];

    DecisionTreeClassifier decisionTreeClassifier = new DecisionTreeClassifier().setMaxDepth(3);
    DecisionTreeClassificationModel model = decisionTreeClassifier.fit(trainingData);

    Dataset<Row> prediction = model.transform(holdOutData);

    System.out.println(model.toDebugString());

    MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
       .setMetricName("accuracy");

    System.out.println("Accuracy of the Decision Tree Model: " + evaluator.evaluate(prediction));

    RandomForestClassifier rf = new RandomForestClassifier().setMaxDepth(3);
    RandomForestClassificationModel randomForestClassificationModel = rf.fit(trainingData);

    Dataset<Row> forestPrediction = randomForestClassificationModel.transform(holdOutData);
    forestPrediction.show();
    System.out.println(randomForestClassificationModel.toDebugString());

    System.out.println("Accuracy of the Random forest Model: " + evaluator.evaluate(forestPrediction));
  }
}
